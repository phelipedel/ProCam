# Documentação Técnica — ProCam v1.4

Este documento detalha a arquitetura interna, decisões de engenharia, pipeline de processamento de vídeo em tempo real, recursos ópticos, design da interface *Obsidian Studio* e guia de solução de problemas do **ProCam**.

---

## 1. Visão Geral da Arquitetura

O **ProCam** foi projetado para oferecer qualidade de estúdio e controles de câmera avançados sem o alto consumo de GPU/VRAM de suítes baseadas em modelos pesados de IA.

### Fluxo do Pipeline de Vídeo

```text
[Webcam Física (MSMF / Hardware Decode)]
        │
        ▼ (Thread Assíncrona: ProCamGrabber — zero fila, zero delay)
[Frame BGR Mais Recente]
        │
        ▼ (Recorte Zero-Copy no NumPy: Zoom + Pan X/Y + Proporção)
[Remap Óptico de Lente (mm)]  ──► Apenas quando Lente ≠ Padrão (CV_16SC2 na área recortada)
        │
        ▼ (Upload único para VRAM — OpenCL UMat: NVIDIA / AMD / Intel)
[Resize GPU + Bokeh Radial GPU + Cores LUT 1D GPU + BGR→I420 GPU]
        │
        ▼ (Opcional: AMD FSR RCAS / RTX Super-Res no plano Y na GPU)
[Download único do buffer I420 (1,5 byte/pixel)]
        │
        ▼ (Opcional: Chroma Denoise U/V + Temporal Denoise Y + Saturação LUT U/V)
[OBS Virtual Camera (Memória Compartilhada I420 → NV12)]
        │
        ▼ (Discord / Meet / Teams / Zoom / Navegadores)
```

---

## 2. Decisões Técnicas e Otimizações

### 2.1 Captura via Media Foundation (`CAP_MSMF`) + Propriedades Paralelas (`CAP_DSHOW`)
- **Problema resolvido:** No Windows, diversas webcams USB 2.0 FHD caem para o formato `YUY2` sem compressão quando abertas via `DirectShow`, ficando travadas em **5 FPS** em 720p/1080p.
- **Solução:** O ProCam prioriza o backend **`CAP_MSMF` (Windows Media Foundation / Camera Frame Server)** com decodificação acelerada por hardware, atingindo imediatamente o limite nativo do sensor (30/60 FPS em Full HD).
- **Janela nativa de Propriedades do Windows:** Como o `CAP_PROP_SETTINGS` é exclusivo do DirectShow, ao clicar em **⚙ Propriedades da Câmera (Windows)** o ProCam abre um handle `CAP_DSHOW` temporário em paralelo (permitido pelo Windows Frame Server) em uma thread dedicada com `CoInitialize(0)`, permitindo ajustar **Exposição à luz, Foco, Brilho e Balanço de Branco** com o vídeo rodando ao vivo.

### 2.2 Aceleração GPU Universal via OpenCL (`cv2.UMat`)
- Todo o processamento pesado de pixels roda via **OpenCL** padrão (compatível com **NVIDIA GeForce/RTX/GTX**, **AMD Radeon** e **Intel Arc/Iris/UHD**), com fallback transparente para CPU.
- **Envio nativo em `I420`:** A `OBS Virtual Camera` opera internamente em `NV12`. Converter `BGR → I420` diretamente na GPU reduz pela metade os bytes transferidos da VRAM para a RAM (1,5 bytes/px em vez de 3 bytes/px) e acelera o envio pelo `pyvirtualcam`.
- **Buffers pré-alocados:** Todos os arrays auxiliares (`out_buf`, `i420_buf`, `p_i420`, buffers de bokeh e denoise) são alocados uma única vez fora do loop principal, evitando pausas do *Garbage Collector*.

### 2.3 Preview Mini-I420 (`656×368`) e Modo Econômico
- O preview na interface *Obsidian Studio* (`CustomTkinter`) é limitado a ~22 FPS (`45 ms`) e construído em **mini-I420 (`656×368`)** no tamanho exato do visor 16:9 (reduzindo os planos `Y` com `INTER_LINEAR` e `U/V` antes da conversão para `RGB`, eliminando redimensionamento extra na PIL e mantendo o custo abaixo de ~0,4 ms mesmo em 1080p).
- A janela aplica barra de título escura nativa do Windows 10/11 via `DwmSetWindowAttribute` e máscara alpha suave pré-calculada para os cantos arredondados do visor.
- Ao alternar para **Modo Econômico**, minimizar a janela ou enviá-la para a **Bandeja do Sistema (`pystray`)**, toda a renderização da interface é pausada enquanto a câmera virtual continua transmitindo normalmente.

---

## 3. Lentes Ópticas (mm)

A simulação de milimetragem combina 3 fatores calculados fora do loop crítico:
1. **Distância focal equivalente (Zoom base):** ajusta o campo de visão assumindo webcam padrão ~26mm (`1.00x` até `2.60x`).
2. **Correção radial de perspectiva (`build_crop_lens_remap`):** utiliza `cv2.convertMaps(..., cv2.CV_16SC2)` aplicado apenas na região já recortada pelo zoom (processando até 4× menos pixels em 85mm/135mm). Valores negativos de `k` (`-0.04` a `-0.18`) corrigem o estufamento central típico de lentes grande-angulares, reduzindo a proeminência do nariz e harmonizando o rosto.
3. **Bokeh radial (`build_bokeh_masks`):** máscara elíptica com transição cúbica (*smoothstep*) pré-calculada mantendo o rosto/ombros 100% nítidos enquanto desfoca gradualmente as bordas na GPU.

---

## 4. Módulo FSR / RTX Super-Res

- **Detecção automática (`detect_universal_gpu`):** consulta o dispositivo OpenCL ativo; se o nome contiver `RTX`, desbloqueia automaticamente o botão **`RTX Super-Res`**. Em GPUs AMD, Intel ou NVIDIA GTX, o modo **`AMD FSR`** permanece totalmente liberado.
- **AMD FSR 1.0 (RCAS):** implementa *Robust Contrast-Adaptive Sharpening* no plano de luminância `Y` usando limites locais (`erode`/`dilate` em cruz 3×3) para evitar halos brancos e artefatos de ringing.
- **RTX Super-Res:** combina upscaling `INTER_CUBIC` na GPU com reconstrução RCAS multi-escala (3×3 + micro-contraste 7×7) no plano `Y`.
- **Perfis:**
  - **Qualidade:** captura e processa na resolução alvo (ex.: `1920x1080`).
  - **Performance (`720p → 1080p`):** reduz a captura USB para `1280x720` e reconstrói para `1920x1080` na GPU.

> **Nota sobre DLSS / SDKs proprietários:** O DLSS (`nvngx_dlss.dll`) é exclusivo para motores 3D (DirectX 12/Vulkan), pois depende de *depth buffer* e *motion vectors* 3D gerados pelo jogo. Já o NVIDIA Maxine Video Effects SDK exige chave NGC e modelos pesados (~1,5 GB de VRAM). O ProCam utiliza processamento OpenCL puro para manter o uso em ~40–60 MB de VRAM e compatibilidade universal.

---

## 5. Telemetria de Referência (1920x1080 @ 60 FPS saída)

Medições reais obtidas em Windows 11 com `FHD Camera` + `NVIDIA RTX 3060`:

| Modo | Tempo médio de processamento | Saída Virtual | Uso estimado VRAM |
| :--- | :---: | :---: | :---: |
| **Padrão (1080p GPU)** | ~6,3 ms/frame | 60 FPS | ~45 MB |
| **RTX Super-Res (1080p)** | ~10,6 ms/frame | 60 FPS | ~55 MB |
| **AMD FSR (1080p RCAS)** | ~11,4 ms/frame | ~60 FPS | ~55 MB |

---

## 6. Estrutura de Arquivos do Projeto

```text
ProCam/
├── procam.py               # Código-fonte principal (Engine de vídeo + GUI Tkinter + Tray)
├── procam.ico              # Ícone multi-resolução (16px a 256px)
├── requirements.txt        # Dependências Python
├── build.bat               # Script de empacotamento portátil via PyInstaller
├── README.md               # Apresentação e guia rápido
├── LICENSE                 # Licença MIT
├── assets/                 # Capturas de tela da interface
└── docs/
    └── DOCUMENTACAO.md     # Esta documentação técnica
```

Em execução, o arquivo `procam_config.json` é criado automaticamente **ao lado do `ProCam.exe`** (ou de `procam.py`), garantindo portabilidade completa.

---

## 7. Solução de Problemas (Troubleshooting)

### A câmera não aparece no Chrome / Edge / Brave
- Verifique se selecionou **`OBS Virtual Camera`** (o nome do driver virtual no Windows) e recarregue a página (`F5`).
- Em instalações antigas do OBS (ex.: OBS 30.0.x no Windows 11), atualize o OBS Studio para a versão mais recente **ou** abra `chrome://flags/#media-foundation-video-capture` (ou `edge://flags/#media-foundation-video-capture`), defina como **Disabled** e reinicie o navegador.

### Erro ao abrir a webcam física ("não enviou imagem")
- Feche completamente aplicativos que travam a webcam com exclusividade (como NVIDIA Broadcast ou outro app de câmera) — inclusive na bandeja do sistema — e clique em **Reconectar (`↻`)**.

### FPS da câmera física abaixo do esperado
- Abra **⚙ Propriedades da Câmera (Windows)** → aba **Controle da câmera**.
- Desmarque **Autom.** em **Exposição à luz** e ajuste para **`-6`** ou **`-7`** com boa iluminação no ambiente. Valores mais altos (`-5` ou `-4`) aumentam o tempo de obturador e limitam fisicamente o FPS do sensor.
