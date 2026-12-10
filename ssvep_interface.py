"""
Interface SSVEP (BCI) em pygame com suporte a OpenBCI Cyton (BrainFlow) e Simulador.

Requisitos:
    python setup_env.py --extras eeg dsp

Execução:
    python ssvep_interface.py --mode sim                      # Modo simulado (padrão)
    python ssvep_interface.py --mode cyton --port /dev/ttyUSB0 # Placa Cyton (Linux)
    python ssvep_interface.py --mode cyton --port COM3         # Placa Cyton (Windows)
    python ssvep_interface.py --mode off                      # Apenas controle manual

Controles:
  - Modo Simulado (--mode sim): Teclas 1, 2, 3, 4, 5 injetam a frequência SSVEP
    dos botões (up, down, left, right, click) no EEG sintético. Tecla 0 desativa.
  - Teste manual: Segurar o mouse sobre um botão, ou setas + ESPAÇO/ENTER
  - TAB: abre/fecha o painel de configuração (frequências, limiar CCA, etc.)
  - M: alterna entre os modos (sim -> cyton -> off)
  - F: tela cheia  |  ESC: fecha o painel (ou sai)
"""
import argparse
import time
import numpy as np
import pygame
from scipy.signal import butter, filtfilt, iirnotch
from sklearn.cross_decomposition import CCA

# Importação opcional do BrainFlow (permite rodar modo simulado mesmo sem o hardware/lib)
try:
    from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
    BRAINFLOW_AVAILABLE = True
except ImportError:
    BRAINFLOW_AVAILABLE = False

# ----------------------------------------------------------------------------
# CONFIGURAÇÃO DO EEG E ESTADO DO BCI
# ----------------------------------------------------------------------------

# Altere esta lista para refletir a ordem exata dos pinos N1P a N8P na sua Cyton.
# A1 e A2 devem ser conectados nos pinos SRB2 (Referência) e BIAS (Terra ativo).
CHANNEL_NAMES = ["O1", "Oz", "O2", "Pz", "P3", "P4", "P7", "P8"]

KEYS = ["up", "down", "left", "right", "click"]
W, H = 1280, 720

# Frequências padrão ajustadas para evitar conflitos de 2º harmônico direto
cfg = {
    "f_up": 10.0,
    "f_down": 12.00,
    "f_left": 15.00,
    "f_right": 13.33,
    "f_click": 10.9,
    "size": 110.0,
    "speed": 250.0,
    "refresh": 120.0,
    "threshold": 0.5,  # Limiar mínimo de correlação CCA
}

FIELDS = [
    ("f_up", "Frequência cima (Hz)"),
    ("f_down", "Frequência baixo (Hz)"),
    ("f_left", "Frequência esquerda (Hz)"),
    ("f_right", "Frequência direita (Hz)"),
    ("f_click", "Frequência clique (Hz)"),
    ("size", "Tamanho do botão (px)"),
    ("speed", "Velocidade cursor (px/s)"),
    ("refresh", "Taxa da tela (Hz)"),
    ("threshold", "Limiar CCA (0.1 - 0.9)"),
]
MINS = {"size": 40.0, "speed": 10.0, "refresh": 1.0, "threshold": 0.05}

BCI_STATE = {
    "mode": "sim",                 # "sim", "cyton" ou "off"
    "serial_port": "/dev/ttyUSB0", # Porta serial do dongle OpenBCI
    "fs": 250,                     # Taxa de amostragem da Cyton (250 Hz)
    "window_sec": 2.0,             # Janela deslizante do buffer (2 segundos = 500 amostras)
    "step_sec": 0.1,              # Passo de classificação (a cada 250 ms)
    "harmonics": 2,                # Harmônicos do CCA (fundamental + 2º harmônico)
    "margin": 0.04,                # Diferença mínima entre 1º e 2º maior score CCA
    "sim_target": None,            # Alvo simulado atualmente ("up", "down", etc.)
    "sim_snr": 1.0,                # Multiplicador da força do sinal SSVEP simulado
    "board": None,
    "eeg_channels": list(range(8)),
    "buffer": None,                # Array (8 canais x N amostras)
    "samples_since_eval": 0,
    "last_sim_time": 0.0,
    "ref_signals": {},             # Senos e cossenos de referência para cada comando
    "last_scores": {k: 0.0 for k in KEYS},
    "last_cmd": None,
    "status_msg": "Iniciando...",
}


def target_freqs():
    return {k: cfg["f_" + k] for k in KEYS}


def init_bci(mode="sim", serial_port="/dev/ttyUSB0", window_sec=2.0):
    """Inicializa a aquisição da placa OpenBCI Cyton ou o gerador sintético."""
    shutdown_bci()
    BCI_STATE["mode"] = mode
    BCI_STATE["serial_port"] = serial_port
    BCI_STATE["window_sec"] = window_sec
    BCI_STATE["samples_since_eval"] = 0
    BCI_STATE["last_scores"] = {k: 0.0 for k in KEYS}
    BCI_STATE["last_cmd"] = None

    if mode == "cyton":
        if not BRAINFLOW_AVAILABLE:
            print("[ERRO] BrainFlow não encontrado! Voltando para modo SIMULADO.")
            print("       Instale com: python setup_env.py --extras eeg dsp")
            BCI_STATE["mode"] = "sim"
        else:
            try:
                BoardShim.enable_dev_board_logger()
                params = BrainFlowInputParams()
                params.serial_port = serial_port
                board_id = BoardIds.CYTON_BOARD.value
                board = BoardShim(board_id, params)
                board.prepare_session()
                board.start_stream(45000)
                BCI_STATE["board"] = board
                BCI_STATE["fs"] = BoardShim.get_sampling_rate(board_id)
                BCI_STATE["eeg_channels"] = BoardShim.get_eeg_channels(board_id)[:8]
                BCI_STATE["status_msg"] = f"Cyton conectada ({serial_port} @ {BCI_STATE['fs']} Hz)"
                print(f"[BCI] {BCI_STATE['status_msg']}")
            except Exception as exc:
                print(f"[ERRO] Falha ao abrir Cyton em {serial_port}: {exc}")
                print("[BCI] Alternando automaticamente para modo SIMULADO.")
                BCI_STATE["mode"] = "sim"

    if BCI_STATE["mode"] == "sim":
        BCI_STATE["fs"] = 250
        BCI_STATE["eeg_channels"] = list(range(8))
        BCI_STATE["last_sim_time"] = time.perf_counter()
        BCI_STATE["status_msg"] = "SIMULADO (Teclas 1-5: simular olhar | 0: parar)"
        print(f"[BCI] {BCI_STATE['status_msg']}")
    elif BCI_STATE["mode"] == "off":
        BCI_STATE["status_msg"] = "BCI Desativado (Apenas controle manual)"
        print(f"[BCI] {BCI_STATE['status_msg']}")

    n_samples = int(BCI_STATE["fs"] * BCI_STATE["window_sec"])
    BCI_STATE["buffer"] = np.zeros((8, n_samples), dtype=np.float64)
    on_stimulus_config_changed(target_freqs(), cfg["refresh"])


def shutdown_bci():
    """Encerra a stream do BrainFlow com segurança."""
    board = BCI_STATE.get("board")
    if board is not None:
        try:
            if board.is_prepared():
                board.stop_stream()
                board.release_session()
                print("[BCI] Sessão da placa Cyton encerrada.")
        except Exception as exc:
            print(f"[AVISO] Erro ao fechar Cyton: {exc}")
        finally:
            BCI_STATE["board"] = None


def build_cca_references(freqs):
    """Pré-calcula as matrizes de referência (seno e cosseno dos harmônicos) para o CCA."""
    if BCI_STATE["buffer"] is None:
        return
    fs = BCI_STATE["fs"]
    n_samples = BCI_STATE["buffer"].shape[1]
    t = np.arange(n_samples, dtype=np.float64) / fs
    refs = {}
    for cmd, f in freqs.items():
        if f <= 0:
            continue
        cols = []
        for h in range(1, BCI_STATE["harmonics"] + 1):
            cols.append(np.sin(2.0 * np.pi * h * f * t))
            cols.append(np.cos(2.0 * np.pi * h * f * t))
        refs[cmd] = np.column_stack(cols)
    BCI_STATE["ref_signals"] = refs


# ----------------------------------------------------------------------------
# FUNÇÕES DE PROCESSAMENTO DO BCI
# ----------------------------------------------------------------------------

def read_eeg_chunk():
    """Lê um bloco de amostras do amplificador de EEG (Cyton) ou gera EEG sintético.
    Retorna um array (8 x amostras) ou None se não houver dados novos."""
    mode = BCI_STATE["mode"]
    if mode == "off":
        return None

    if mode == "cyton":
        board = BCI_STATE["board"]
        if board is None or board.get_board_data_count() == 0:
            return None
        data = board.get_board_data()
        eeg_chunk = data[BCI_STATE["eeg_channels"], :]
        return eeg_chunk if eeg_chunk.shape[1] > 0 else None

    # Modo Simulado: gera amostras na taxa de 250 Hz conforme o relógio real
    now = time.perf_counter()
    dt = now - BCI_STATE["last_sim_time"]
    n_new = int(dt * BCI_STATE["fs"])
    if n_new <= 0:
        return None
    BCI_STATE["last_sim_time"] += n_new / BCI_STATE["fs"]

    t0 = now - dt
    t = t0 + np.arange(n_new, dtype=np.float64) / BCI_STATE["fs"]

    # Ruído de fundo de EEG (~15 uV RMS) + leve interferência de rede (60 Hz)
    chunk = np.random.normal(0.0, 15.0, size=(8, n_new))
    line_noise = 8.0 * np.sin(2.0 * np.pi * 60.0 * t)
    chunk += line_noise

    sim_target = BCI_STATE["sim_target"]
    if sim_target in KEYS:
        sim_f = cfg["f_" + sim_target]
        if sim_f > 0:
            snr = BCI_STATE["sim_snr"]
            # Resposta SSVEP fundamental + 2º harmônico
            ssvep = snr * (
                12.0 * np.sin(2.0 * np.pi * sim_f * t)
                + 5.0 * np.sin(2.0 * np.pi * 2.0 * sim_f * t + 0.3)
            )
            # Canais occipitais (O1, Oz, O2) recebem peso maior que os parietais
            for idx, ch_name in enumerate(CHANNEL_NAMES):
                weight = 1.0 if ch_name.upper() in ("O1", "OZ", "O2") else 0.45
                chunk[idx, :] += weight * ssvep

    return chunk


def preprocess_eeg(chunk):
    """Pré-processamento: atualiza o buffer circular e, a cada `step_sec`,
    aplica remoção DC, filtro Notch (60 Hz) e Passa-Banda (4-45 Hz)."""
    buf = BCI_STATE["buffer"]
    n_new = chunk.shape[1]
    n_buf = buf.shape[1]

    if n_new >= n_buf:
        buf[:, :] = chunk[:, -n_buf:]
    else:
        buf[:, :-n_new] = buf[:, n_new:]
        buf[:, -n_new:] = chunk

    BCI_STATE["samples_since_eval"] += n_new
    step_samples = int(BCI_STATE["fs"] * BCI_STATE["step_sec"])
    if BCI_STATE["samples_since_eval"] < step_samples:
        return None
    BCI_STATE["samples_since_eval"] = 0

    fs = BCI_STATE["fs"]
    # 1. Remoção de offset DC por canal
    sig = buf - np.mean(buf, axis=1, keepdims=True)

    # 2. Filtro Notch em 60 Hz (rede elétrica)
    b_notch, a_notch = iirnotch(60.0, Q=30.0, fs=fs)
    sig = filtfilt(b_notch, a_notch, sig, axis=1)

    # 3. Filtro Butterworth Passa-Banda 4ª ordem (4 a 45 Hz)
    nyq = 0.5 * fs
    b_bp, a_bp = butter(4, [4.0 / nyq, 45.0 / nyq], btype="band")
    sig = filtfilt(b_bp, a_bp, sig, axis=1)

    return sig


def extract_ssvep_features(signal, target_freqs):
    """Extrai a correlação canônica máxima (CCA) para cada frequência-alvo.
    Retorna um dict {comando: correlacao_cca}."""
    if signal is None:
        return None

    if not BCI_STATE["ref_signals"]:
        build_cca_references(target_freqs)

    X = signal.T  # shape: (n_samples, 8)
    scores = {}
    cca = CCA(n_components=1)

    for cmd, f in target_freqs.items():
        if f <= 0 or cmd not in BCI_STATE["ref_signals"]:
            scores[cmd] = 0.0
            continue
        Y_ref = BCI_STATE["ref_signals"][cmd]
        if Y_ref.shape[0] != X.shape[0]:
            build_cca_references(target_freqs)
            Y_ref = BCI_STATE["ref_signals"][cmd]

        U, V = cca.fit_transform(X, Y_ref)
        corr = np.corrcoef(U[:, 0], V[:, 0])[0, 1]
        scores[cmd] = float(np.nan_to_num(corr, nan=0.0))

    BCI_STATE["last_scores"] = scores
    return scores


def classify_command(features):
    """Decide o comando a partir das características CCA usando limiar e margem.
    Retorna "up", "down", "left", "right", "click" ou None."""
    if not features:
        return None

    ranked = sorted(features.items(), key=lambda item: item[1], reverse=True)
    best_cmd, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0

    if best_score >= cfg["threshold"] and (best_score - second_score) >= BCI_STATE["margin"]:
        BCI_STATE["last_cmd"] = best_cmd
        return best_cmd

    BCI_STATE["last_cmd"] = None
    return None


def get_bci_command(target_freqs):
    """Pipeline completo: aquisição -> pré-processamento -> features -> decisão."""
    chunk = read_eeg_chunk()
    if chunk is None:
        return None
    signal = preprocess_eeg(chunk)
    if signal is None:
        return None
    features = extract_ssvep_features(signal, target_freqs)
    cmd = classify_command(features)
    if cmd is not None:
        on_command_executed(cmd)
    return cmd


def on_command_executed(command):
    """Gancho chamado quando um comando é aplicado (log no console e marcador BrainFlow)."""
    scores_str = " ".join(f"{k}:{v:.2f}" for k, v in BCI_STATE["last_scores"].items())
    print(f"[BCI CMD] {command.upper():5s} | {scores_str}")
    board = BCI_STATE.get("board")
    if board is not None and BCI_STATE["mode"] == "cyton":
        try:
            marker_val = float(KEYS.index(command) + 1) if command in KEYS else 99.0
            board.insert_marker(marker_val)
        except Exception:
            pass


def on_frame_presented(frame_index, timestamp):
    """Gancho chamado a cada quadro exibido."""
    pass


def on_stimulus_config_changed(freqs, refresh_rate):
    """Gancho chamado quando as frequências ou a taxa da tela são alteradas."""
    build_cca_references(freqs)


# ----------------------------------------------------------------------------
# INTERFACE GRÁFICA (PYGAME)
# ----------------------------------------------------------------------------

BG = (0, 0, 0)
WHITE = (255, 255, 255)
PURPLE = (138, 43, 226)
GREEN = (57, 255, 20)
CYAN = (0, 210, 255)
YELLOW = (255, 215, 0)
GRAY = (150, 150, 150)


def button_rects():
    s, m = int(cfg["size"]), 24
    centers = {
        "up": (W // 2, m + s // 2),
        "down": (W // 2, H - m - s // 2),
        "left": (m + s // 2, H // 2),
        "right": (W - m - s // 2, H // 2),
        "click": (m + s // 2, m + s // 2),  # canto superior esquerdo
    }
    rects = {}
    for k, (cx, cy) in centers.items():
        r = pygame.Rect(0, 0, s, s)
        r.center = (cx, cy)
        rects[k] = r
    return rects


def fmt(v):
    return str(int(v)) if float(v).is_integer() else f"{v:.2f}".rstrip("0").rstrip(".")


def draw_hud(screen, small_font):
    """Desenha um pequeno painel no canto superior direito com os scores CCA e status."""
    x0, y0 = W - 265, 16
    box = pygame.Rect(x0 - 10, y0 - 8, 260, 155)
    pygame.draw.rect(screen, (18, 18, 18), box, border_radius=8)
    pygame.draw.rect(screen, (60, 60, 60), box, 1, border_radius=8)

    mode_str = BCI_STATE["mode"].upper()
    sim_info = f" [Alvo: {BCI_STATE['sim_target']}]" if (BCI_STATE["mode"] == "sim" and BCI_STATE["sim_target"]) else ""
    header = small_font.render(f"BCI: {mode_str}{sim_info}", True, CYAN)
    screen.blit(header, (x0, y0))

    y = y0 + 22
    thresh = cfg["threshold"]
    bar_max_w = 130

    for k in KEYS:
        score = max(0.0, min(1.0, BCI_STATE["last_scores"].get(k, 0.0)))
        is_best = (BCI_STATE["last_cmd"] == k)
        color = GREEN if is_best else (YELLOW if score >= thresh else GRAY)

        lbl = small_font.render(f"{k:5s} ({cfg['f_' + k]:g}Hz)", True, color)
        screen.blit(lbl, (x0, y))

        # Barra de progresso do CCA
        bx = x0 + 105
        by = y + 3
        pygame.draw.rect(screen, (40, 40, 40), (bx, by, bar_max_w, 10))
        pygame.draw.rect(screen, color, (bx, by, int(bar_max_w * score), 10))

        # Linha vertical indicando o limiar (threshold)
        tx = bx + int(bar_max_w * min(1.0, thresh))
        pygame.draw.line(screen, WHITE, (tx, by - 1), (tx, by + 11), 1)

        y += 22


def main():
    parser = argparse.ArgumentParser(description="Interface SSVEP com OpenBCI Cyton e Simulador.")
    parser.add_argument("--mode", choices=["sim", "cyton", "off"], default="sim",
                        help="Modo de operação: 'sim' (simulado), 'cyton' (placa OpenBCI) ou 'off'")
    parser.add_argument("--port", default="/dev/ttyUSB0",
                        help="Porta serial do dongle Cyton (ex: /dev/ttyUSB0 no Linux ou COM3 no Windows)")
    parser.add_argument("--window", type=float, default=2.0,
                        help="Tamanho da janela de análise SSVEP em segundos (padrão: 2.0)")
    args = parser.parse_args()

    init_bci(mode=args.mode, serial_port=args.port, window_sec=args.window)

    pygame.init()
    pygame.display.set_caption("Interface SSVEP - OpenBCI Cyton / Simulador")
    try:
        screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE, vsync=1)
    except pygame.error:
        screen = pygame.display.set_mode((W, H), pygame.RESIZABLE)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 24)
    small = pygame.font.SysFont(None, 20)

    cur = [W / 2, H / 2]
    circles = []          # cada círculo: [x, y, raio]
    held = {k: False for k in KEYS}
    ext_until = {k: 0.0 for k in KEYS}
    mouse_btn = None
    last_click = 0.0
    frame = 0
    panel_open = False
    editing = None        # nome do campo em edição
    buf = ""
    fps_n, fps_t, fps_val = 0, time.perf_counter(), 0.0

    keymap = {
        pygame.K_UP: "up", pygame.K_DOWN: "down", pygame.K_LEFT: "left",
        pygame.K_RIGHT: "right", pygame.K_SPACE: "click", pygame.K_RETURN: "click",
    }
    sim_keymap = {
        pygame.K_1: "up", pygame.K_KP1: "up",
        pygame.K_2: "down", pygame.K_KP2: "down",
        pygame.K_3: "left", pygame.K_KP3: "left",
        pygame.K_4: "right", pygame.K_KP4: "right",
        pygame.K_5: "click", pygame.K_KP5: "click",
    }

    panel = pygame.Rect(0, 0, 420, 515)
    panel.center = (W // 2, H // 2)

    def field_rect(i):
        return pygame.Rect(panel.right - 130, panel.top + 50 + i * 42, 110, 30)

    def commit():
        nonlocal editing, buf
        if editing is not None:
            try:
                v = max(float(buf.replace(",", ".")), MINS.get(editing, 0.0))
                cfg[editing] = v
                on_stimulus_config_changed(target_freqs(), cfg["refresh"])
            except ValueError:
                pass
        editing, buf = None, ""

    def do_click():
        for c in reversed(circles):
            if ((cur[0] - c[0]) ** 2 + (cur[1] - c[1]) ** 2) ** 0.5 <= c[2]:
                c[2] = min(c[2] * 1.25, min(W, H) / 2)  # círculo existente: aumenta
                return
        circles.append([cur[0], cur[1], 30])             # novo círculo roxo

    running = True
    while running:
        now = time.perf_counter()
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if editing is not None:
                    if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_TAB):
                        commit()
                    elif e.key == pygame.K_ESCAPE:
                        editing, buf = None, ""
                    elif e.key == pygame.K_BACKSPACE:
                        buf = buf[:-1]
                    elif e.unicode and e.unicode in "0123456789.,":
                        buf += e.unicode
                elif e.key == pygame.K_TAB:
                    panel_open = not panel_open
                elif e.key == pygame.K_f:
                    pygame.display.toggle_fullscreen()
                elif e.key == pygame.K_m:
                    # Alterna entre modos em tempo de execução
                    modes = ["sim", "cyton", "off"]
                    next_m = modes[(modes.index(BCI_STATE["mode"]) + 1) % len(modes)]
                    init_bci(mode=next_m, serial_port=BCI_STATE["serial_port"], window_sec=BCI_STATE["window_sec"])
                elif e.key == pygame.K_ESCAPE:
                    if panel_open:
                        panel_open = False
                    else:
                        running = False
                elif e.key in sim_keymap and BCI_STATE["mode"] == "sim":
                    target = sim_keymap[e.key]
                    BCI_STATE["sim_target"] = target
                    print(f"[SIM] Simulando foco visual em '{target.upper()}' ({cfg['f_' + target]} Hz)")
                elif e.key in (pygame.K_0, pygame.K_KP0) and BCI_STATE["mode"] == "sim":
                    BCI_STATE["sim_target"] = None
                    print("[SIM] Foco simulado removido (apenas ruído de EEG)")
                elif e.key in keymap:
                    held[keymap[e.key]] = True
            elif e.type == pygame.KEYUP and e.key in keymap:
                held[keymap[e.key]] = False
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if panel_open:
                    commit()
                    for i, (name, _) in enumerate(FIELDS):
                        if field_rect(i).collidepoint(e.pos):
                            editing, buf = name, fmt(cfg[name])
                else:
                    for k, r in button_rects().items():
                        if r.collidepoint(e.pos):
                            mouse_btn = k
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                mouse_btn = None

        # Comando vindo do pipeline BCI SSVEP
        cmd = get_bci_command(target_freqs())
        if cmd in KEYS:
            ext_until[cmd] = now + 0.30

        def active(k):
            return held[k] or mouse_btn == k or ext_until[k] > now

        dt = min(clock.tick() / 1000.0, 0.1)
        v = cfg["speed"] * dt
        if active("up"):    cur[1] -= v
        if active("down"):  cur[1] += v
        if active("left"):  cur[0] -= v
        if active("right"): cur[0] += v
        cur[0] = max(0, min(W, cur[0]))
        cur[1] = max(0, min(H, cur[1]))
        if active("click") and now - last_click > 0.7:
            last_click = now
            do_click()

        # Desenho da interface
        screen.fill(BG)
        for x, y, r in circles:
            pygame.draw.circle(screen, PURPLE, (int(x), int(y)), int(r))

        rects = button_rects()
        for k, r in rects.items():
            f = cfg["f_" + k]
            on = f <= 0 or ((frame * f / cfg["refresh"]) % 1.0) < 0.5  # onda quadrada por quadros
            if on:
                pygame.draw.rect(screen, WHITE, r)
            # Destaca com borda verde o botão atualmente detectado pelo BCI
            if ext_until[k] > now:
                pygame.draw.rect(screen, GREEN, r.inflate(8, 8), 3)

        cx, cy = int(cur[0]), int(cur[1])
        pygame.draw.circle(screen, GREEN, (cx, cy), 10, 2)
        pygame.draw.line(screen, GREEN, (cx - 16, cy), (cx + 16, cy), 2)
        pygame.draw.line(screen, GREEN, (cx, cy - 16), (cx, cy + 16), 2)

        # Rodapé de ajuda e HUD de correlação CCA
        footer_txt = f"TAB: config | M: modo ({BCI_STATE['mode']}) | {BCI_STATE['status_msg']}"
        screen.blit(small.render(footer_txt, True, (110, 110, 110)), (10, H - 24))
        draw_hud(screen, small)

        if panel_open:
            pygame.draw.rect(screen, (17, 17, 17), panel, border_radius=10)
            pygame.draw.rect(screen, (68, 68, 68), panel, 1, border_radius=10)
            screen.blit(font.render("Configuração", True, WHITE), (panel.left + 20, panel.top + 15))
            for i, (name, label) in enumerate(FIELDS):
                screen.blit(font.render(label, True, (220, 220, 220)), (panel.left + 20, panel.top + 57 + i * 42))
                fr = field_rect(i)
                pygame.draw.rect(screen, BG, fr)
                pygame.draw.rect(screen, WHITE if editing == name else (85, 85, 85), fr, 1)
                txt = (buf + "_") if editing == name else fmt(cfg[name])
                screen.blit(font.render(txt, True, WHITE), (fr.left + 8, fr.top + 6))
            y = panel.top + 50 + len(FIELDS) * 42 + 6
            screen.blit(small.render("Taxa medida: %.1f Hz" % fps_val, True, GRAY), (panel.left + 20, y))
            screen.blit(small.render("Clique no campo, digite e Enter. 0 Hz = fixo.", True, GRAY), (panel.left + 20, y + 22))

        pygame.display.flip()
        on_frame_presented(frame, time.perf_counter())
        frame += 1
        fps_n += 1
        t = time.perf_counter()
        if t - fps_t >= 1.0:
            fps_val, fps_n, fps_t = fps_n / (t - fps_t), 0, t

    shutdown_bci()
    pygame.quit()


if __name__ == "__main__":
    main()