"""Interface de traduction fr <-> bambara (Gradio).

Prerequis : avoir fait le notebook 05 (dossier models/nllb-fr-bam-lora, ou ADAPTER_NAME). Lancement :

    bash lancer_interface.sh        (ou : python app/demo_gradio.py)

Puis ouvrir http://127.0.0.1:7860 dans le navigateur Windows (WSL n'ouvre pas de navigateur tout seul).
Sur une carte de moins de 6 Go, un seul modele est charge (mode economique).
"""

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
# Adaptateur à utiliser : par défaut celui du notebook 05. Pour en essayer un autre (notebook 07) :
#   ADAPTER_NAME=nllb-fr-bam-lora-train_plus_10000 bash lancer_interface.sh
ADAPTER_NAME = os.environ.get("ADAPTER_NAME", "nllb-fr-bam-lora")
ADAPTER_DIR = ROOT / "models" / ADAPTER_NAME
MODEL_NAME = "facebook/nllb-200-distilled-600M"
FR, BAM = "fra_Latn", "bam_Latn"
MAX_CHARS = 2000

device = "cuda" if torch.cuda.is_available() else "cpu"
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3 if device == "cuda" else 0.0
LOW_VRAM = device == "cuda" and vram_gb < 6
BATCH_SIZE = 1 if LOW_VRAM else 8

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def _finish(m):
    if device == "cuda":
        m = m.half()   # fp16 d'abord sur le processeur : evite un pic de memoire video
    return m.to(device).eval()


has_adapter = ADAPTER_DIR.exists()
if has_adapter:
    from peft import PeftModel

    peft_model = PeftModel.from_pretrained(AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME), str(ADAPTER_DIR))
    if LOW_VRAM:
        # Un seul modele en memoire : NLLB de base = ce modele avec l'adaptateur desactive.
        model_fr_bam = _finish(peft_model)
        model_base = None
    else:
        model_fr_bam = _finish(peft_model.merge_and_unload())
        model_base = _finish(AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME))
    FR_BAM_LABEL = "Français → Bambara (modèle fine-tuné)"
else:
    print(f"Adaptateur introuvable ({ADAPTER_DIR}) : fr -> bam utilisera NLLB de base.")
    model_base = _finish(AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME))
    model_fr_bam = model_base
    FR_BAM_LABEL = "Français → Bambara (NLLB de base)"

DIRECTIONS = {
    FR_BAM_LABEL: (FR, BAM, model_fr_bam),
    "Bambara → Français (NLLB de base)": (BAM, FR, model_base),
}


def translate(model, texts, src, tgt, num_beams=4, max_new_tokens=192):
    tokenizer.src_lang = src
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt),
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
        )
    return tokenizer.batch_decode(out, skip_special_tokens=True)


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def run(text, direction, beams):
    text = (text or "").strip()
    if not text:
        return ""
    if len(text) > MAX_CHARS:
        return f"Texte trop long ({len(text)} caractères, maximum {MAX_CHARS})."
    src, tgt, model = DIRECTIONS[direction]
    outputs = []
    sentences = split_sentences(text)
    for i in range(0, len(sentences), BATCH_SIZE):
        batch = sentences[i:i + BATCH_SIZE]
        if model is None:  # mode economique : adaptateur desactive pour obtenir NLLB de base
            with model_fr_bam.disable_adapter():
                outputs += translate(model_fr_bam, batch, src, tgt, num_beams=int(beams))
        else:
            outputs += translate(model, batch, src, tgt, num_beams=int(beams))
    return " ".join(outputs)


import time

import gradio as gr

# ---- Interface visuelle JALIKUMA ----
# Couleur principale : violet foncé #46063A
PALETTE = "violet_fonce"
# Taille du texte : 1.0 = normale, 0.9 = 10 % plus petit, 1.1 = 10 % plus grand (agit sur tout le site)
TEXT_SCALE = 1.0

PALETTES = {
    "violet_fonce": ("#46063A", "#6B245B", "violet"),
    "violet": ("#7C3AED", "#2563EB", "violet"),
    "orange": ("#F97316", "#DC2626", "orange"),
    "vert": ("#059669", "#0891B2", "emerald"),
    "bleu": ("#2563EB", "#0EA5E9", "blue"),
    "rose": ("#DB2777", "#7C3AED", "pink"),
}
C1, C2, HUE = PALETTES.get(PALETTE, PALETTES["violet_fonce"])
GR_MAJOR = int(gr.__version__.split(".")[0])
LABEL_FR_BAM, LABEL_BAM_FR = list(DIRECTIONS)[0], list(DIRECTIONS)[1]

if PALETTE == "violet_fonce":
    HUE = gr.themes.Color(
        c50="#F8F4F7", c100="#F0E6ED", c200="#DFC9D8",
        c300="#C59DB9", c400="#966487", c500="#46063A",
        c600="#3F0534", c700="#38052E", c800="#300427",
        c900="#260320", c950="#1D0318",
    )
THEME = gr.themes.Soft(primary_hue=HUE, neutral_hue="slate", radius_size="lg")

CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700;800&display=swap');

:root {
  --plum: #46063A; --plum-hover: #5B1A50; --line: #E8E8E8; --chip: #F3F3F3;
  --mono: 'JetBrains Mono', Consolas, 'SFMono-Regular', Menlo, 'Liberation Mono', 'Segoe UI', monospace;
}
html { scroll-behavior: smooth; font-size: __SCALE__%; }

/* ---------- une seule police pour tout le site, jamais de petit texte ---------- */
html, body, .gradio-container, .gradio-container * { font-family: var(--mono) !important; }
.gradio-container { color-scheme: light; max-width: 1360px !important; margin: 0 auto !important;
  background: #FFFFFF !important; font-size: 1rem !important; }
.gradio-container :where(span, p, label, button, li, td, th, small, input, textarea, a) { font-size: max(1rem, 1em) !important; }
.gradio-container h3 { font-size: 1.4rem !important; font-weight: 700; }
footer { display: none !important; }
#workspace, #tool-tabs, #footer-note { scroll-margin-top: 100px; }

/* ---------- barre fixe : les lettres disparaissent, la bulle reste ---------- */
#topbar { position: fixed; top: 0; left: 0; right: 0; z-index: 1000;
  background: rgb(255 255 255 / calc(__P__ * .94));
  -webkit-backdrop-filter: blur(calc(__P__ * 14px)); backdrop-filter: blur(calc(__P__ * 14px));
  border-bottom: 1px solid rgb(0 0 0 / calc(__P__ * .08)); }
#topbar .inner { max-width: 1360px; margin: 0 auto; display: flex; align-items: center; gap: 36px;
  padding: calc(26px - __P__ * 12px) 28px calc(16px - __P__ * 5px); }
#topbar-spacer { height: 98px; }
#topbar .wordmark, #topbar .wordmark:hover { display: inline-block; white-space: nowrap; line-height: 1;
  font-weight: 800; font-size: 2.1rem !important; letter-spacing: -0.05em; text-transform: uppercase;
  color: #000 !important; text-decoration: none !important; }
.wm-l { display: inline-block; margin-right: calc(__P__ * -.55em); opacity: calc(1 - __P__ * 1.8); }
.wm-i { position: relative; display: inline-block; margin: 0 calc(__P__ * .24em); }
.wm-i .glyph { display: inline-block; opacity: calc(1 - __P__ * 2); }
.bubble { position: absolute; left: 50%; transform: translateX(-50%);
  top: calc(-.27em + __P__ * .32em); width: calc(.36em + __P__ * .6em); height: calc(.36em + __P__ * .6em);
  background: var(--plum); border-radius: 50% 50% 50% 16%; }
.bubble::before { content: ""; position: absolute; left: 50%; top: 50%; width: .08em; height: .08em;
  border-radius: 50%; background: #fff; transform: translate(-50%, -50%);
  box-shadow: -.19em 0 0 #fff, .19em 0 0 #fff; opacity: calc((__P__ - .45) * 2.2); }
#topbar .links { display: flex; gap: 34px; }
#topbar .links a { color: #555 !important; font-size: 1rem !important; text-decoration: none !important; }
#topbar .links a:hover { color: var(--plum) !important; }
#topbar .spacer { flex: 1; }
.pill-btn { display: inline-block; padding: calc(14px - __P__ * 4px) 28px; border-radius: 999px; font-size: 1.05rem !important; font-weight: 500;
  text-decoration: none !important; transition: background .15s ease; }
.pill-btn.primary { background: var(--plum); color: #fff !important; box-shadow: 0 8px 20px rgba(70,6,58,.2); }
.pill-btn.primary:hover { background: var(--plum-hover); }
.pill-btn.ghost { background: #fff; color: #111 !important; border: 1px solid var(--line); }
.pill-btn.ghost:hover { border-color: var(--plum); color: var(--plum) !important; }

/* ---------- haut de page ---------- */
#hero { display: grid; grid-template-columns: 1.3fr .7fr; gap: 48px; align-items: start; padding: 28px 8px 28px; }
#hero h1 { font-weight: 500; letter-spacing: -0.05em; font-size: clamp(2.1rem, 4.5vw, 3.9rem) !important;
  line-height: 1.1; color: #111; margin: 0; }
#hero h1 .muted { color: #6B6B6B; }
#hero .lead { color: #666; font-size: 1.2rem !important; line-height: 1.6; margin: 14px 0 22px; }
#hero .sub { color: #9A9A9A; font-size: 1rem !important; margin: 0; }
.hero-actions { display: flex; flex-wrap: wrap; gap: 16px; margin: 36px 0 22px; }
.chips { display: flex; flex-wrap: wrap; gap: 12px; }
.chip { background: var(--chip); border: 1px solid #EAEAEA; color: #444; border-radius: 999px; padding: 9px 20px; font-size: 1rem !important; }

.section { padding: 44px 8px 14px; }
.section h2 { font-weight: 700; font-size: clamp(1.7rem, 3.1vw, 2.4rem) !important; letter-spacing: -0.05em; color: #0B0B0B; margin: 0 0 12px; }
.section p { color: #6B6B6B; font-size: 1.15rem !important; line-height: 1.6; max-width: 800px; margin: 0; }

/* ---------- zone de traduction ---------- */
#workspace { background: #fff; border: 1px solid var(--line); border-radius: 30px; padding: 24px !important;
  box-shadow: 0 18px 50px rgba(0,0,0,.05); margin-top: 14px; }
.lang-label { color: #111; font-weight: 700; font-size: 1.15rem; margin: 6px 0 10px; }
.gradio-container textarea {
  border-radius: 18px !important; border: 1px solid #E2E2E2 !important; background: #FAFAFA !important;
  min-height: 240px !important; font-size: 1.15rem !important; line-height: 1.6 !important;
}
#output textarea { background: #F8F4F7 !important; border-left: 5px solid var(--plum) !important; }
#translate-btn { background: var(--plum) !important; color: #fff !important; border: 0 !important; border-radius: 999px !important;
  font-size: 1.15rem !important; font-weight: 700 !important; min-height: 56px !important; box-shadow: 0 8px 20px rgba(70,6,58,.22); }
#translate-btn:hover { background: var(--plum-hover) !important; }
#swap-btn, #secondary-btn { background: #fff !important; border: 1px solid var(--line) !important; color: #111 !important;
  border-radius: 999px !important; font-size: 1rem !important; font-weight: 500 !important; min-height: 56px !important; }
#swap-btn { color: var(--plum) !important; }
#swap-btn:hover, #secondary-btn:hover { border-color: var(--plum) !important; }
#status { color: #6B6B6B; font-size: 1rem !important; text-align: center; }
#counter { color: #8A8A8A; font-size: 1rem !important; text-align: right; }
.note { color: #8A8A8A; font-size: 1rem !important; }

/* ---------- onglets, historique ---------- */
#tool-tabs { margin-top: 26px; }
#tool-tabs button[role="tab"] { font-size: 1.1rem !important; padding: 12px 20px !important; }
#tool-tabs button[role="tab"].selected { color: var(--plum) !important; border-color: var(--plum) !important; }
#history-panel { background: #fff; border: 1px solid var(--line); border-radius: 20px; padding: 18px; }
.history-item { padding: 14px 16px; border-radius: 14px; background: #F6F6F6; margin: 9px 0; color: #222; font-size: 1rem !important; line-height: 1.55; }
.history-item .tr { color: var(--plum); }
.history-empty { color: #8A8A8A; font-size: 1rem !important; }

/* ---------- pied de page ---------- */
#footer-note { text-align: center; color: #8A8A8A; font-size: 1rem !important; line-height: 1.7; padding: 34px 10px 14px; }
#footer-note .foot-brand { font-weight: 800; font-size: 1.4rem !important; letter-spacing: -0.05em; color: #000; margin-bottom: 6px; }

@media (max-width: 900px) {
  #hero { grid-template-columns: 1fr; gap: 24px; padding-top: 24px; }
  #topbar .links { display: none; }
  #topbar .wordmark, #topbar .wordmark:hover { font-size: 1.6rem !important; }
  #topbar-spacer { height: 82px; }
  #workspace { padding: 14px !important; }
  .gradio-container textarea { min-height: 180px !important; font-size: 1.05rem !important; }
}
""".replace("__P__", "var(--p,0)").replace("__SCALE__", f"{TEXT_SCALE * 100:g}")

# Script (dans <head>) : calcule --p (0 en haut, 1 après 140 px de défilement). Les styles ci-dessus s'en servent.
SCROLL_HEAD = """<script>
(function () {
  var root = document.documentElement, busy = false, RANGE = 140;
  function update() {
    var p = Math.min(Math.max(window.scrollY / RANGE, 0), 1);
    root.style.setProperty("--p", p.toFixed(3));
    busy = false;
  }
  window.addEventListener("scroll", function () {
    if (!busy) { busy = true; requestAnimationFrame(update); }
  }, { passive: true });
  update();
})();
</script>"""

TOPBAR = """
<div id="topbar">
  <div class="inner">
    <a class="wordmark" href="#workspace" aria-label="JALIKUMA"><span class="wm-l">J</span><span class="wm-l">A</span><span class="wm-l">L</span><span class="wm-i"><span class="glyph">I</span><span class="bubble"></span></span><span class="wm-l">K</span><span class="wm-l">U</span><span class="wm-l">M</span><span class="wm-l">A</span></a>
    <div class="links">
      <a href="#workspace">Traduction</a>
      <a href="#tool-tabs">Exemples</a>
      <a href="#footer-note">À propos</a>
    </div>
    <div class="spacer"></div>
    <a class="pill-btn primary" href="#workspace">Traduire</a>
  </div>
</div>
<div id="topbar-spacer"></div>
"""

HERO = """
<div id="hero">
  <div>
    <h1>La parole<br><span class="muted">sans frontières</span></h1>
    <div class="hero-actions">
      <a class="pill-btn primary" href="#workspace">Commencer à traduire</a>
      <a class="pill-btn ghost" href="#tool-tabs">Voir les exemples</a>
    </div>
    <div class="chips">
      <span class="chip">Français ↔ Bambara</span>
      <span class="chip">Modèle NLLB-200 + LoRA</span>
      <span class="chip">Usage non commercial</span>
      <span class="chip">À vérifier par un locuteur</span>
    </div>
  </div>
  <div>
    <p class="lead">Traduisez simplement entre le français et le bambara, directement dans votre navigateur.</p>
    <p class="sub">Français · Bambara · Traduction automatique</p>
  </div>
</div>
<div class="section">
  <h2>Traduire un texte</h2>
  <p>Choisissez le sens, saisissez votre texte, puis lancez la traduction.</p>
</div>
"""

FOOTER = """
<div id="footer-note">
  <div class="foot-brand">JALIKUMA</div>
  Traduction automatique français ↔ bambara · Mali<br>
  Les traductions peuvent contenir des erreurs : faites-les vérifier par un locuteur.<br>
  Modèle : NLLB-200 (Meta) · Données : MAFAND-MT (Masakhane) · Licence CC BY-NC-4.0
</div>
"""

EXAMPLES = [
    ["Bonjour, comment allez-vous aujourd'hui ?", LABEL_FR_BAM, 2 if LOW_VRAM else 4],
    ["Le ministre a annoncé la réouverture des écoles lundi prochain.", LABEL_FR_BAM, 2 if LOW_VRAM else 4],
    ["Irrégularités financières.", LABEL_FR_BAM, 2 if LOW_VRAM else 4],
    ["I ni sogoma, i ka kɛnɛ wa ?", LABEL_BAM_FR, 2 if LOW_VRAM else 4],
]


def counter(text):
    return f"{len(text or '')} / {MAX_CHARS} caractères"


def _esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_history(items):
    if not items:
        return '<div id="history-panel"><div class="history-empty">Aucune traduction récente pour le moment.</div></div>'
    rows = []
    for source, target in reversed(items[-5:]):
        rows.append(f'<div class="history-item"><b>{_esc(source)}</b><br><span class="tr">↳ {_esc(target)}</span></div>')
    return '<div id="history-panel">' + "".join(rows) + "</div>"


def translate_ui(text, direction, beams, history):
    text = (text or "").strip()
    history = list(history or [])
    if not text:
        return "", "Saisissez un texte pour commencer.", render_history(history), history
    t0 = time.time()
    out = run(text, direction, beams)
    if out.startswith("Texte trop long"):
        return out, "La limite de caractères est dépassée.", render_history(history), history
    n = len(split_sentences(text))
    history.append((text, out))
    history = history[-20:]
    return out, f"Traduction terminée · {time.time() - t0:.1f} s · {n} phrase(s)", render_history(history), history


def swap(text_in, text_out, direction):
    new_dir = LABEL_BAM_FR if direction == LABEL_FR_BAM else LABEL_FR_BAM
    return text_out or text_in, "", new_dir, ""


blocks_kwargs = {"title": "JALIKUMA — Traduction français ↔ bambara"}
if GR_MAJOR < 6:                       # Gradio 5 : le style se donne à gr.Blocks
    blocks_kwargs.update(theme=THEME, css=CSS, head=SCROLL_HEAD)

with gr.Blocks(**blocks_kwargs) as demo:
    gr.HTML(TOPBAR + HERO)
    history_state = gr.State([])
    with gr.Column(elem_id="workspace"):
        direction = gr.Radio(choices=[LABEL_FR_BAM, LABEL_BAM_FR], value=LABEL_FR_BAM,
                             label="Sens de traduction", interactive=True)
        with gr.Row(equal_height=True):
            with gr.Column(scale=1):
                gr.Markdown('<div class="lang-label">Texte à traduire</div>')
                text_in = gr.Textbox(label="Votre texte", lines=8, max_lines=12,
                                     placeholder="Saisissez votre texte ici…")
                count = gr.Markdown(counter(""), elem_id="counter")
            with gr.Column(scale=1, elem_id="output"):
                gr.Markdown('<div class="lang-label">Traduction</div>')
                text_out = gr.Textbox(label="Résultat de la traduction", lines=8,
                                      placeholder="La traduction apparaîtra ici…", interactive=False)
                gr.Markdown('<div class="note">La traduction générée peut nécessiter une vérification.</div>')
        with gr.Row():
            swap_btn = gr.Button("⇄ Inverser les langues", elem_id="swap-btn", scale=1)
            btn = gr.Button("✦　Traduire", variant="primary", elem_id="translate-btn", scale=2)
            clear_btn = gr.Button("Effacer", elem_id="secondary-btn", scale=1)
        info = gr.Markdown("", elem_id="status")
        with gr.Accordion("Paramètres avancés", open=False):
            beams = gr.Slider(1, 4, value=(2 if LOW_VRAM else 4), step=1,
                              label="Qualité (faisceaux) — plus élevé = plus lent")
    with gr.Tabs(elem_id="tool-tabs"):
        with gr.Tab("Exemples"):
            gr.Markdown("Cliquez sur un exemple pour le charger dans la zone de traduction.")
            gr.Examples(examples=EXAMPLES, inputs=[text_in, direction, beams],
                        label="Exemples pour essayer")
        with gr.Tab("Historique"):
            gr.Markdown("### Traductions récentes")
            history_view = gr.HTML(render_history([]))
    gr.HTML(FOOTER)

    text_in.change(counter, text_in, count)
    btn.click(translate_ui, [text_in, direction, beams, history_state],
              [text_out, info, history_view, history_state])
    text_in.submit(translate_ui, [text_in, direction, beams, history_state],
                   [text_out, info, history_view, history_state])
    swap_btn.click(swap, [text_in, text_out, direction], [text_in, text_out, direction, info])
    clear_btn.click(lambda: ("", "", ""), None, [text_in, text_out, info])

if __name__ == "__main__":
    print("Modèles chargés. Ouvre http://127.0.0.1:7860 dans le navigateur Windows.")
    LAUNCH = dict(server_name="127.0.0.1", server_port=7860, inbrowser=False)
    if GR_MAJOR >= 6:                  # Gradio 6 : le style se donne à launch()
        try:
            demo.launch(theme=THEME, css=CSS, head=SCROLL_HEAD, **LAUNCH)
        except TypeError:
            try:
                demo.launch(theme=THEME, css=CSS, **LAUNCH)
            except TypeError:
                demo.launch(**LAUNCH)
    else:
        demo.launch(**LAUNCH)
