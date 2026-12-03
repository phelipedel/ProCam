# 🎥 ProCam — Estúdio de Câmera Virtual Leve para Windows

![Plataforma](https://img.shields.io/badge/Plataforma-Windows%2010%2F11-0078D6?style=for-the-badge&logo=windows)
![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-OpenCL%20(NVIDIA%20%7C%20AMD%20%7C%20Intel)-76B900?style=for-the-badge)
![Licença](https://img.shields.io/badge/Licença-MIT-22C55E?style=for-the-badge)

O **ProCam** é um aplicativo leve, portátil e gratuito para Windows que transforma qualquer webcam comum em uma câmera de estúdio — com **Zoom digital**, **simulação de lentes (24mm a 135mm)**, **formatos verticais (9:16 / 4:5 / 1:1 / Círculo)**, **correção de cores via LUT**, **anti-granulado**, aceleração **GPU OpenCL (NVIDIA, AMD e Intel)** com **AMD FSR / RTX Super-Res** e acesso direto ao **painel de Propriedades da Câmera do Windows**.

Transmita direto para a **OBS Virtual Camera** (com o OBS fechado!) e use no **Discord, Google Meet, Zoom, Microsoft Teams, navegadores** e qualquer outro programa — consumindo uma fração mínima de CPU/GPU (~40–60 MB de VRAM contra ~1.500 MB do NVIDIA Broadcast).

---

## 📸 Interface do ProCam (v1.4 — Obsidian Studio)

<p align="center">
  <img src="./assets/procam-main.png" alt="ProCam v1.4 — Painel Obsidian Studio (Lentes mm)" width="840" />
</p>

| FSR / RTX Super-Res | Formato, Câmera & Enquadramento |
| :---: | :---: |
| <img src="./assets/procam-fsr-rtx.png" alt="ProCam v1.4 — Aba FSR / RTX" width="420" /> | <img src="./assets/procam-formato.png" alt="ProCam v1.4 — Aba Formato" width="420" /> |

> **Novo na v1.4:** layout widescreen em 2 colunas (*Obsidian Studio*) com barra de título escura nativa no Windows 10/11, viewfinder 16:9 arredondado (`656×368`) com HUD óptico ao vivo, telemetria tabular (`CAM`, `SAÍDA`, `LAT`), switches modernos e **duplo clique nas pílulas de valor para resetar sliders individualmente**.

---

## ✨ Principais Recursos

### 🔭 Lentes por Milimetragem (mm)
| Lente | Categoria | Efeito no rosto e enquadramento |
| :--- | :--- | :--- |
| **Padrão** | Original *(Máximo FPS)* | Imagem 100% original da webcam sem distorção nem desfoque (~6 ms em Full HD). |
| **24–28mm** | Grande-angular *(1x)* | Campo amplo estilo câmera padrão de celular, mostrando mais do ambiente. |
| **35mm** | Grande-angular suave | Equilíbrio entre você e o cenário com leve correção de bordas (`1.22x`). |
| **50mm** | *"Cinquentinha"* / Normal | Proporções naturais muito próximas ao que o olho humano vê ao vivo (`1.55x`). |
| **85mm** | Lente de Retrato | Reduz a aparência de nariz grande, deixa o rosto mais simétrico e desfoca o fundo (`2.00x`). |
| **135mm** | Teleobjetiva média | Compressão harmônica do rosto com desfoque de fundo intenso (`2.60x`). |

### ⚡ Aceleração GPU + AMD FSR / RTX Super-Res
- **GPU OpenCL Universal:** detecta e acelera automaticamente em placas **NVIDIA**, **AMD Radeon** e **Intel Arc/Iris/UHD** (com fallback automático para CPU).
- **AMD FSR 1.0 (RCAS):** reconstrução de nitidez adaptativa sem halo branco disponível para **qualquer GPU**.
- **RTX Super-Res (Exclusivo NVIDIA RTX):** desbloqueado automaticamente ao detectar uma placa **NVIDIA RTX**, aplicando upscaling cúbico + micro-reconstrução RCAS multi-escala.
- **Modo Performance (`720p → 1080p`):** captura mais leve em 720p e reconstrói para Full HD 1080p.

### 📐 Formatos de Câmera & Enquadramento
- **Formatos prontos:** `16:9 (Normal)`, `9:16 (Vertical / Comprido)`, `4:5 (Vertical Compacto)`, `3:4 (Retrato Largo)`, `1:1 (Quadrado)` e `Círculo (Redondo)`.
- **Fundo personalizável:** `Preto`, `Desfoque (Blur)` ultra leve ou `Cinza Escuro`, com opção de **Cantos arredondados**.
- **Controles direto no vídeo:** roda do mouse para **Zoom (`1.0x`–`4.0x`)**, arrastar para **enquadrar (Pan/Tilt)** e duplo clique para **resetar**.

### 🎨 Cores, Limpeza & Controles do Windows
- **6 Presets de Cor (1 clique):** `Natural`, `Estúdio`, `Quente`, `Cinema`, `Vívido` e `Noite (+Luz)` + sliders finos (`Brilho`, `Contraste`, `Sombras/Gama`, `Temperatura`, `Saturação`) via tabela **LUT 1D na GPU (~0,9 ms)**.
- **Anti-Granulado & Nitidez:** limpa ruído colorido (*chroma noise*) nos planos U/V + filtro temporal adaptativo (sem efeito fantasma ao se mexer) + nitidez apenas na luminância `Y`.
- **⚙ Propriedades da Câmera (Windows):** abre a janela nativa DirectShow (`Video Proc Amp` + `Controle da câmera` com Exposição e Foco) com o vídeo rodando ao vivo!
- **⬇ Modo Bandeja (System Tray):** minimiza perto do relógio e pausa a renderização do preview para consumo mínimo.
- **100% Portátil:** salva suas configurações automaticamente em `procam_config.json` ao lado do executável.

---

## 📋 Requisitos

1. **Windows 10 ou Windows 11 (64-bit)**.
2. **Driver `OBS Virtual Camera`** instalado (basta ter o [OBS Studio](https://obsproject.com/) instalado no PC — **o OBS não precisa ficar aberto**).

---

## 🚀 Como Usar

### Opção 1 — Executável Portátil (Recomendado)
1. Baixe o arquivo **`ProCam.exe`** na aba **[Releases](../../releases)** deste repositório.
2. Execute com 2 cliques (não precisa instalar Python nem dependências).
3. No **Discord, Google Meet, Zoom, Teams ou Navegador**, selecione **`OBS Virtual Camera`** como sua câmera.

> **Dica para navegadores (Chrome / Edge / Brave):** se `OBS Virtual Camera` não aparecer na lista de câmeras do navegador no Windows 11, atualize o OBS Studio para a versão mais recente ou desative a flag `chrome://flags/#media-foundation-video-capture` (ou `edge://flags/#media-foundation-video-capture`) e reinicie o navegador.

### Opção 2 — Rodar pelo Código-Fonte (Python)
```powershell
git clone https://github.com/phelipedel/ProCam.git
cd ProCam
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python procam.py
```

### Compilar o `.exe` Portátil
Com o ambiente virtual criado e as dependências instaladas, basta executar:
```powershell
.\build.bat
```
O executável único com ícone embutido será gerado em `dist\ProCam.exe`.

---

## 📚 Documentação Técnica

Para detalhes completos da arquitetura, pipeline de vídeo (MSMF vs DirectShow), fórmula óptica das lentes, algoritmo FSR RCAS, telemetria de desempenho e guia de solução de problemas, consulte:

➡️ **[docs/DOCUMENTACAO.md](./docs/DOCUMENTACAO.md)**

---

## 📄 Licença

Distribuído sob a licença **MIT**. Veja [LICENSE](./LICENSE) para mais informações.
