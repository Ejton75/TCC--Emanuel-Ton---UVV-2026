# Interface Cérebro-Computador (ICC) Baseada em SSVEP para Controle de Cursor

Protótipo de baixo custo de uma Interface Cérebro-Computador não invasiva em malha fechada, baseada no paradigma **SSVEP** (*Steady-State Visual Evoked Potentials*), para movimentação bidimensional de cursor e execução de seleção (`click`).

Este repositório reúne o código-fonte e a documentação técnica desenvolvidos no Trabalho de Conclusão de Curso (TCC) apresentado à **Universidade Vila Velha (UVV)** em 2026.

> **Status do projeto:** Versão estática referente à entrega do TCC. O repositório é disponibilizado publicamente para fins de reprodutibilidade acadêmica e **não se encontra sob manutenção ativa**.

---

## Principais Características

* **Aquisição de EEG:** 8 canais a 250 Hz via biblioteca `BrainFlow` (compatível com placa OpenBCI Cyton), seguindo o Sistema Internacional 10–20 (`O1`, `Oz`, `O2`, `Pz`, `P3`, `P4`, `P7`, `P8`; referência/terra em `A1`/`A2` nos pinos `SRB2` e `BIAS`).
* **Modo Simulado Integrado (`--mode sim`):** Gerador sintético de sinais de EEG em tempo real (250 Hz) com ruído gaussiano, interferência de 60 Hz e injeção sob demanda de componentes SSVEP (fundamental e 2º harmônico) para testes sem hardware físico.
* **Estimulação Visual:** Interface em `pygame` (1280 × 720 px, 120 Hz, `vsync=1`) com 5 alvos de alto contraste em fundo preto:
  * `up`: `10,0 Hz`
  * `down`: `12,0 Hz`
  * `left`: `15,0 Hz`
  * `right`: `13,33 Hz`
  * `click`: `10,9 Hz`
* **Processamento e Classificação:** Janela deslizante de 2,0 s (500 amostras) com passo de 0,1 s, remoção de *offset* DC, filtro *Notch* (60 Hz, Q = 30) e passa-banda Butterworth de 4ª ordem (4–45 Hz) com fase zero (`filtfilt`), seguidos de Análise de Correlação Canônica (**CCA**, 2 harmônicos) com limiar `ρ(1) ≥ 0,50` e margem `ρ(1) - ρ(2) ≥ 0,04`.

---

## Pré-requisitos e Instalação

* **Python 3.9 ou superior** (Windows, Linux ou macOS).
* Monitor preferencialmente configurado em **120 Hz** (ou taxa compatível com os divisores das frequências escolhidas).

1. Clone o repositório:

```bash
git clone [https://github.com/](https://github.com/)<SEU-USUARIO>/<NOME-DO-REPO>.git
cd <NOME-DO-REPO>
```

2. Configure o ambiente virtual e instale as dependências utilizando o script automatizado:

```bash
python setup_env.py
```

Alternativamente, instale as versões exatas travadas no arquivo de *lock*:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -r requirements.lock.txt
```

---

## Como Executar

A aplicação principal (`ssvep_interface.py`) opera em três modos selecionáveis por linha de comando:

```bash
# Modo com hardware real (placa compatível com OpenBCI Cyton via porta serial USB)
python ssvep_interface.py --mode cyton

# Modo simulado (sem necessidade de placa conectada)
python ssvep_interface.py --mode sim

# Modo manual (calibração e teste da interface gráfica)
python ssvep_interface.py --mode off
```

> Caso o hardware ou a biblioteca de comunicação não estejam disponíveis ao iniciar em `--mode cyton`, o sistema realiza *fallback* automático para o modo simulado.

### Atalhos de Teclado em Tempo de Execução

* **`M`**: alterna entre os modos de operação (`cyton`, `sim`, `off`).
* **`TAB`**: abre o painel de configuração em tempo real (com reconstrução automática das referências da CCA ao alterar frequências).
* **`1` a `5`** *(no modo `sim`)*: injeta sinal SSVEP sintético correspondente a cada um dos cinco comandos.

---

## Hardware e Créditos de Terceiros

O protótipo físico foi montado utilizando:

* **Headset:** Estrutura impressa em 3D baseada no projeto aberto **Ultracortex Mark III** da OpenBCI ([Documentação oficial](https://docs.openbci.com/Deprecated/MarkIII/)). Os arquivos `.STL` originais pertencem à OpenBCI e não são redistribuídos neste repositório. Para reforço estrutural dos *octabolts*, utilizou-se reorientação a 45° com aletas geradas pela ferramenta [Support Fins](https://printfins.com/).
* **Aquisição e Sensores:** Placa compatível com OpenBCI Cyton (8 canais, ADS1299, 250 Hz), eletrodos secos de cobre revestidos com Ag/AgCl (16 pinos) e eletrodos auriculares (*ear-clip*) para referência/terra.

---

## Aviso de Segurança

Este software tem finalidade estritamente **acadêmica e experimental** e não constitui um dispositivo médico. A interface utiliza estímulos visuais cintilantes entre 10 Hz e 15 Hz, faixa que pode desencadear crises em indivíduos com **epilepsia fotossensível** ou causar fadiga visual em uso prolongado.

---

## Licença

Este projeto está licenciado sob a **Licença MIT** — consulte o arquivo [`LICENSE`](LICENSE) para mais detalhes.

**Autor:** Emanuel Joaquim Pereira Ton — Universidade Vila Velha (UVV), 2026.
