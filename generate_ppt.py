"""
Crime Monitoring System (CMS) – Professional Project Review PPT Generator
Generates a polished PowerPoint presentation with diagrams and explanations.
"""

import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.oxml.ns import qn

# ── Color Palette ─────────────────────────────────────────────────────────────
BG_DARK      = RGBColor(0x0D, 0x11, 0x17)   # Near-black background
BG_CARD      = RGBColor(0x16, 0x1B, 0x25)   # Card background
ACCENT_BLUE  = RGBColor(0x00, 0x7A, 0xFF)   # Primary accent
ACCENT_CYAN  = RGBColor(0x00, 0xD4, 0xAA)   # Secondary accent
ACCENT_RED   = RGBColor(0xFF, 0x17, 0x44)   # Danger/alert
ACCENT_ORANGE= RGBColor(0xFF, 0x6D, 0x00)   # Caution
ACCENT_YELLOW= RGBColor(0xFF, 0xD6, 0x00)   # Warning
ACCENT_GREEN = RGBColor(0x00, 0xE6, 0x76)   # Observe/success
TEXT_WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
TEXT_GRAY    = RGBColor(0xA0, 0xA8, 0xB8)
TEXT_LIGHT   = RGBColor(0xCC, 0xD0, 0xD8)
BORDER_DIM   = RGBColor(0x2A, 0x30, 0x3C)
ACCENT_PURPLE= RGBColor(0x8B, 0x5C, 0xF6)


def set_slide_bg(slide, color=BG_DARK):
    """Set a solid dark background for the slide."""
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text_box(slide, left, top, width, height, text, font_size=18,
                 color=TEXT_WHITE, bold=False, alignment=PP_ALIGN.LEFT,
                 font_name="Calibri"):
    """Helper to add a styled text box."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = font_name
    p.alignment = alignment
    return txBox


def add_bullet_slide_content(slide, items, left, top, width, height,
                              font_size=14, color=TEXT_LIGHT, font_name="Calibri"):
    """Add bulleted list content."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = item
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.font.name = font_name
        p.space_after = Pt(6)
        p.level = 0
    return txBox


def add_rounded_rect(slide, left, top, width, height, text, fill_color,
                     text_color=TEXT_WHITE, font_size=11, bold=True):
    """Add a rounded rectangle shape with centered text."""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = fill_color
    shape.line.width = Pt(1)

    tf = shape.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = text_color
    p.font.bold = bold
    p.alignment = PP_ALIGN.CENTER
    tf.paragraphs[0].space_before = Pt(0)
    tf.paragraphs[0].space_after = Pt(0)
    # Vertical centering
    tf.word_wrap = True
    try:
        txBody = tf._txBody
        bodyPr = txBody.find(qn('a:bodyPr'))
        if bodyPr is not None:
            bodyPr.set('anchor', 'ctr')
    except:
        pass

    return shape


def add_oval(slide, left, top, width, height, text, fill_color,
             text_color=TEXT_WHITE, font_size=10, bold=True):
    """Add an oval shape with centered text."""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.OVAL, left, top, width, height
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = fill_color
    shape.line.width = Pt(1)

    tf = shape.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = text_color
    p.font.bold = bold
    p.alignment = PP_ALIGN.CENTER
    try:
        txBody = tf._txBody
        bodyPr = txBody.find(qn('a:bodyPr'))
        if bodyPr is not None:
            bodyPr.set('anchor', 'ctr')
    except:
        pass
    return shape


def add_arrow(slide, start_left, start_top, end_left, end_top, color=ACCENT_BLUE):
    """Add a connector arrow between two points."""
    connector = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, start_left, start_top, end_left, end_top
    )
    connector.line.color.rgb = color
    connector.line.width = Pt(2)
    # add arrowhead
    connector.line._ln.append(
        connector.line._ln.makeelement(qn('a:tailEnd'), {'type': 'triangle', 'w': 'med', 'len': 'med'})
    )
    return connector


def add_line(slide, start_left, start_top, end_left, end_top, color=BORDER_DIM, width=1):
    """Add a simple line."""
    connector = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, start_left, start_top, end_left, end_top
    )
    connector.line.color.rgb = color
    connector.line.width = Pt(width)
    return connector


def add_section_header(slide, number, title, subtitle=""):
    """Add a consistent section header with number badge."""
    # Number badge
    add_rounded_rect(slide, Inches(0.5), Inches(0.3), Inches(0.5), Inches(0.4),
                     number, ACCENT_BLUE, TEXT_WHITE, 14, True)
    # Title
    add_text_box(slide, Inches(1.15), Inches(0.25), Inches(8), Inches(0.5),
                 title, 28, TEXT_WHITE, True)
    # Subtitle line
    if subtitle:
        add_text_box(slide, Inches(1.15), Inches(0.7), Inches(8), Inches(0.3),
                     subtitle, 12, TEXT_GRAY, False)
    # Separator line
    add_line(slide, Inches(0.5), Inches(1.05), Inches(9.5), Inches(1.05),
             ACCENT_BLUE, 2)


# ══════════════════════════════════════════════════════════════════════════════
#  SLIDE BUILDERS
# ══════════════════════════════════════════════════════════════════════════════

def build_title_slide(prs):
    """Slide 1: Title Slide"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout
    set_slide_bg(slide)

    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0),
                                  Inches(10), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT_BLUE
    bar.line.fill.background()

    # Title
    add_text_box(slide, Inches(1), Inches(2.0), Inches(8), Inches(1),
                 "Crime Monitoring System", 40, TEXT_WHITE, True)

    # Subtitle
    add_text_box(slide, Inches(1), Inches(2.8), Inches(8), Inches(0.5),
                 "Real-Time AI-Powered Surveillance & Threat Detection", 18, ACCENT_CYAN, False)

    # Divider
    add_line(slide, Inches(1), Inches(3.5), Inches(4), Inches(3.5), ACCENT_BLUE, 3)

    # Description
    add_text_box(slide, Inches(1), Inches(3.8), Inches(7.5), Inches(1),
                 "Project Review Presentation", 16, TEXT_GRAY, False)

    # Feature pills
    features = ["YOLOv5 Weapon Detection", "MobileNetV2 Violence Detection",
                "LBPH Face Recognition", "Multi-Level Alert Engine"]
    x_start = Inches(1)
    for i, feat in enumerate(features):
        add_rounded_rect(slide, x_start + Inches(i * 2.1), Inches(4.5),
                         Inches(1.95), Inches(0.35), feat, BG_CARD,
                         ACCENT_CYAN, 9, False)

    # Tech stack row
    add_text_box(slide, Inches(1), Inches(5.3), Inches(8), Inches(0.3),
                 "Flask  •  Python  •  OpenCV  •  PyTorch  •  SQLite  •  Docker",
                 12, TEXT_GRAY, False)

    # Bottom bar
    bar2 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(7.44),
                                   Inches(10), Inches(0.06))
    bar2.fill.solid()
    bar2.fill.fore_color.rgb = ACCENT_BLUE
    bar2.line.fill.background()


def build_agenda_slide(prs):
    """Slide 2: Agenda / Table of Contents"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_section_header(slide, "📋", "Agenda", "Project Review – Table of Contents")

    items = [
        ("01", "Process Model", "Incremental development lifecycle with iterative refinement", ACCENT_BLUE),
        ("02", "Mathematical Model", "Formal equations for detection, recognition & alert generation", ACCENT_CYAN),
        ("03", "Architectural Model", "3-tier system architecture with parallel inference pipeline", ACCENT_GREEN),
        ("04", "Component Diagram", "Modular decomposition of system components", ACCENT_PURPLE),
        ("05", "Deployment Diagram", "Docker-containerized deployment on host infrastructure", ACCENT_ORANGE),
        ("06", "NP-Completeness", "Complexity analysis & approximation strategies", ACCENT_RED),
    ]

    y = Inches(1.4)
    for num, title, desc, color in items:
        add_rounded_rect(slide, Inches(0.6), y, Inches(0.55), Inches(0.55),
                         num, color, TEXT_WHITE, 16, True)
        add_text_box(slide, Inches(1.35), y, Inches(3), Inches(0.35),
                     title, 17, TEXT_WHITE, True)
        add_text_box(slide, Inches(1.35), y + Inches(0.3), Inches(7.5), Inches(0.3),
                     desc, 11, TEXT_GRAY, False)
        y += Inches(0.85)


def build_process_model_slide(prs):
    """Slide 3 & 4: Process Model – Incremental Model"""
    # ── Slide 3: Diagram ──
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_section_header(slide, "01", "Process Model", "Incremental Development Model")

    # Draw Incremental Model phases as cascading blocks
    phases = [
        ("Increment 1\nCore Pipeline", "Camera capture\nFrame preprocessing\nBasic detection loop", ACCENT_BLUE),
        ("Increment 2\nAI Models", "YOLOv5 weapon detection\nMobileNetV2 violence\nLBPH face recognition", ACCENT_CYAN),
        ("Increment 3\nAlert Engine", "Multi-condition logic\n4-level alert system\nDatabase logging", ACCENT_GREEN),
        ("Increment 4\nWeb Interface", "Flask dashboard\nMJPEG streaming\nREST API endpoints", ACCENT_PURPLE),
        ("Increment 5\nDeployment", "Docker containerization\nModel hot-reload\nProduction hardening", ACCENT_ORANGE),
    ]

    x = Inches(0.3)
    for i, (title, desc, color) in enumerate(phases):
        # Phase box
        box_w = Inches(1.75)
        box_h = Inches(2.3)
        y_top = Inches(1.4) + Inches(i * 0.25)

        add_rounded_rect(slide, x, y_top, box_w, Inches(0.5),
                         title, color, TEXT_WHITE, 9, True)

        # Description card below
        desc_box = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, x, y_top + Inches(0.55),
            box_w, Inches(1.1)
        )
        desc_box.fill.solid()
        desc_box.fill.fore_color.rgb = BG_CARD
        desc_box.line.color.rgb = color
        desc_box.line.width = Pt(1)
        tf = desc_box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = desc
        p.font.size = Pt(8)
        p.font.color.rgb = TEXT_LIGHT
        p.font.name = "Calibri"

        # Arrow to next
        if i < len(phases) - 1:
            add_arrow(slide,
                      x + box_w, y_top + Inches(0.25),
                      x + box_w + Inches(0.15), y_top + Inches(0.5),
                      color)

        x += Inches(1.9)

    # Label at bottom
    add_text_box(slide, Inches(0.5), Inches(4.6), Inches(9), Inches(0.8),
                 "Each increment delivers a fully functional, tested subsystem. "
                 "New increments are integrated on top of prior stable builds. "
                 "The system grows from a basic camera pipeline (Inc. 1) to a fully "
                 "deployed, containerized AI surveillance platform (Inc. 5).",
                 11, TEXT_GRAY, False)

    # ── Slide 4: Explanation ──
    slide2 = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide2)
    add_section_header(slide2, "01", "Process Model – Why Incremental?",
                       "Justification & Benefits")

    reasons = [
        "✦  Parallel Development: AI model training (Inc. 2) can proceed independently from UI (Inc. 4)",
        "✦  Early Feedback: Working camera pipeline available from Increment 1 for testing",
        "✦  Risk Mitigation: Each increment is self-contained; failures don't cascade",
        "✦  Model Iteration: ML models can be retrained and swapped without system downtime",
        "✦  Continuous Integration: Docker deployment (Inc. 5) validates all prior increments",
    ]
    add_bullet_slide_content(slide2, reasons,
                              Inches(0.7), Inches(1.3), Inches(8.5), Inches(2.5),
                              13, TEXT_LIGHT)

    # Lifecycle diagram: Requirements → Design → Code → Test → Deploy (circular)
    stages = ["Requirements", "Design", "Implement", "Test", "Integrate"]
    cx, cy = Inches(5), Inches(5.0)
    import math
    radius = Inches(1.2)
    n = len(stages)
    positions = []
    for i in range(n):
        angle = -math.pi / 2 + (2 * math.pi * i / n)
        px = int(cx + radius * math.cos(angle))
        py = int(cy + radius * math.sin(angle))
        positions.append((px, py))

    colors = [ACCENT_BLUE, ACCENT_CYAN, ACCENT_GREEN, ACCENT_YELLOW, ACCENT_ORANGE]
    for i, (stage, (px, py)) in enumerate(zip(stages, positions)):
        add_oval(slide2, px - Inches(0.5), py - Inches(0.22),
                 Inches(1.0), Inches(0.44), stage, colors[i],
                 TEXT_WHITE, 9, True)

    # Arrows between stages
    for i in range(n):
        j = (i + 1) % n
        sx, sy = positions[i]
        ex, ey = positions[j]
        add_arrow(slide2, sx + Inches(0.2), sy + Inches(0.15),
                  ex - Inches(0.05), ey - Inches(0.05), TEXT_GRAY)


def build_mathematical_model_slides(prs):
    """Slides 5 & 6: Mathematical Model"""
    # ── Slide 5: Detection Equations ──
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_section_header(slide, "02", "Mathematical Model",
                       "Formal Equations for Detection & Classification")

    equations = [
        ("Algorithm 1: Pre-Processing",
         "f(I) = CLAHE(LAB(I)) if μ(Gray(I)) < 60\n"
         "Augment: {Rescale(640²), Rotate(±15°), HFlip, VFlip, Brightness(0.5–1.5)}",
         ACCENT_BLUE),
        ("Algorithm 2: Weapon Detection (YOLOv5)",
         "P(weapon|x) = σ(W·φ(x) + b),  Loss = Σ[-yᵢlog(ŷᵢ) + λ||W||²]\n"
         "SGD: W ← W - η(∂L/∂W + 2λW),  η=0.01, momentum=0.937, λ=0.0005",
         ACCENT_CYAN),
        ("Algorithm 3: Violence Detection (MobileNetV2)",
         "V(frame) = σ(FC₂(ReLU(FC₁(GAP(MNv2(I₁₂₈))))))\n"
         "Loss = -Σ yₖlog(ŷₖ),  Adam optimizer, EarlyStopping(patience=5)",
         ACCENT_GREEN),
        ("Algorithm 4: Face Recognition (LBPH)",
         "LBP(xc,yc) = Σ s(gₚ - gc)·2ᵖ,  p=0..15,  R=2\n"
         "d(H_test, H_train) = Σ (hᵢ-kᵢ)²/(hᵢ+kᵢ+ε),  Match if d < 65",
         ACCENT_PURPLE),
    ]

    y = Inches(1.25)
    for title, eq, color in equations:
        # Title label
        add_rounded_rect(slide, Inches(0.5), y, Inches(3.2), Inches(0.32),
                         title, color, TEXT_WHITE, 10, True)
        # Equation box
        eq_box = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), y + Inches(0.38),
            Inches(9), Inches(0.85)
        )
        eq_box.fill.solid()
        eq_box.fill.fore_color.rgb = BG_CARD
        eq_box.line.color.rgb = color
        eq_box.line.width = Pt(1)
        tf = eq_box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = eq
        p.font.size = Pt(11)
        p.font.color.rgb = TEXT_LIGHT
        p.font.name = "Consolas"
        y += Inches(1.4)

    # ── Slide 6: Alert Engine Math ──
    slide2 = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide2)
    add_section_header(slide2, "02", "Mathematical Model – Alert Engine",
                       "Algorithm 5: Multi-Condition Alert Logic")

    # Truth table style diagram
    alert_levels = [
        ("DANGER", "WD ∧ ABD ∧ FD ∧ Fl=S  ∨  WD ∧ FD ∧ Fl=S  ∨  WD ∧ ABD ∧ IPETO", ACCENT_RED),
        ("CAUTION", "ABD ∧ FD ∧ Fl=S  ∨  WD ∧ ABD ∧ ¬FD  ∨  WD ∧ Fl=U  ∨  WD ∧ IPETO", ACCENT_ORANGE),
        ("WARNING", "FD ∧ Fl=S ∧ ¬WD  ∨  ABD ∧ IPETO ∧ ¬WD  ∨  FD ∧ Fl=U ∧ ABD", ACCENT_YELLOW),
        ("OBSERVE", "Fl=LE (Law Enforcer present)  ∨  FD ∧ Fl=U ∧ ¬ABD ∧ ¬WD  ∨  default", ACCENT_GREEN),
    ]

    # Variables legend
    add_text_box(slide2, Inches(0.5), Inches(1.2), Inches(9), Inches(0.4),
                 "Variables:  WD = Weapon Detected  |  FD = Face Detected  |  "
                 "Fl = Face Label (S=Suspect, U=Unknown, LE=Law Enforcer)  |  "
                 "ABD = Abnormal Behaviour  |  IPETO = Individuals Present Except Those Observed",
                 10, TEXT_GRAY, False)

    y = Inches(1.8)
    for level, formula, color in alert_levels:
        # Level badge
        add_rounded_rect(slide2, Inches(0.5), y, Inches(1.2), Inches(0.65),
                         level, color, TEXT_WHITE if color != ACCENT_YELLOW else BG_DARK, 14, True)
        # Formula box
        fx = slide2.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.85), y,
            Inches(7.6), Inches(0.65)
        )
        fx.fill.solid()
        fx.fill.fore_color.rgb = BG_CARD
        fx.line.color.rgb = color
        fx.line.width = Pt(1)
        tf = fx.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = formula
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.font.name = "Consolas"
        try:
            txBody = tf._txBody
            bodyPr = txBody.find(qn('a:bodyPr'))
            if bodyPr is not None:
                bodyPr.set('anchor', 'ctr')
        except:
            pass
        y += Inches(0.8)

    # Composite score formula
    add_text_box(slide2, Inches(0.5), Inches(5.2), Inches(9), Inches(0.3),
                 "Composite Threat Score:  T = α·P(weapon) + β·P(violence) + γ·(1 - d_LBPH/100) + δ·IPETO",
                 12, ACCENT_CYAN, True, PP_ALIGN.CENTER, "Consolas")
    add_text_box(slide2, Inches(0.5), Inches(5.5), Inches(9), Inches(0.3),
                 "where α=0.4, β=0.3, γ=0.2, δ=0.1 are empirically tuned weights",
                 10, TEXT_GRAY, False, PP_ALIGN.CENTER)


def build_architectural_model_slides(prs):
    """Slides 7 & 8: Architectural Model"""
    # ── Slide 7: High-Level Architecture Diagram ──
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_section_header(slide, "03", "Architectural Model",
                       "3-Tier System Architecture with Parallel Inference")

    # ── Tier 1: Presentation Layer ──
    add_rounded_rect(slide, Inches(0.4), Inches(1.3), Inches(9.2), Inches(0.35),
                     "PRESENTATION LAYER  (Jinja2 Templates + MJPEG Stream)", ACCENT_BLUE,
                     TEXT_WHITE, 11, True)

    ui_modules = ["Dashboard", "Suspect DB", "Training", "History"]
    for i, mod in enumerate(ui_modules):
        add_rounded_rect(slide, Inches(0.5 + i * 2.3), Inches(1.75),
                         Inches(2.0), Inches(0.4), mod, BG_CARD,
                         TEXT_LIGHT, 10, False)

    # Arrows from Tier 1 to Tier 2
    add_arrow(slide, Inches(5), Inches(2.2), Inches(5), Inches(2.5), ACCENT_BLUE)

    # ── Tier 2: Application / Logic Layer ──
    add_rounded_rect(slide, Inches(0.4), Inches(2.55), Inches(9.2), Inches(0.35),
                     "APPLICATION LAYER  (Flask + REST API + Inference Pipeline)", ACCENT_CYAN,
                     TEXT_WHITE, 11, True)

    app_modules = [
        ("cms.py\nFlask App", ACCENT_CYAN),
        ("inference.py\nPipeline", ACCENT_GREEN),
        ("camera.py\nCapture", ACCENT_BLUE),
        ("alert_engine.py\nAlgorithm 5", ACCENT_RED),
    ]
    for i, (mod, col) in enumerate(app_modules):
        add_rounded_rect(slide, Inches(0.5 + i * 2.3), Inches(3.0),
                         Inches(2.0), Inches(0.55), mod, BG_CARD,
                         col, 9, True)

    # Arrows from Tier 2 to Algorithms
    add_arrow(slide, Inches(5), Inches(3.65), Inches(5), Inches(3.95), ACCENT_GREEN)

    # ── Algorithm Layer ──
    add_rounded_rect(slide, Inches(0.4), Inches(3.95), Inches(9.2), Inches(0.35),
                     "AI / ML ALGORITHM LAYER", ACCENT_GREEN,
                     TEXT_WHITE, 11, True)

    algo_modules = [
        ("Algo 1\nPreprocess", ACCENT_BLUE),
        ("Algo 2\nYOLOv5", ACCENT_CYAN),
        ("Algo 3\nMobileNetV2", ACCENT_GREEN),
        ("Algo 4\nLBPH", ACCENT_PURPLE),
    ]
    for i, (mod, col) in enumerate(algo_modules):
        add_rounded_rect(slide, Inches(0.5 + i * 2.3), Inches(4.4),
                         Inches(2.0), Inches(0.55), mod, BG_CARD,
                         col, 9, True)

    # Arrow to Tier 3
    add_arrow(slide, Inches(5), Inches(5.05), Inches(5), Inches(5.35), ACCENT_PURPLE)

    # ── Tier 3: Data Layer ──
    add_rounded_rect(slide, Inches(0.4), Inches(5.35), Inches(9.2), Inches(0.35),
                     "DATA LAYER  (SQLite + Model Files + Logs)", ACCENT_PURPLE,
                     TEXT_WHITE, 11, True)

    data_modules = ["cms.db\n(SQLite)", "models/\n(.pt, .keras, .yml)", "logs/\n(cms.log)", "data/\n(Datasets)"]
    for i, mod in enumerate(data_modules):
        add_rounded_rect(slide, Inches(0.5 + i * 2.3), Inches(5.8),
                         Inches(2.0), Inches(0.5), mod, BG_CARD,
                         TEXT_GRAY, 9, False)

    # ── Slide 8: Pipeline Flow ──
    slide2 = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide2)
    add_section_header(slide2, "03", "Architectural Model – Inference Pipeline",
                       "Data Flow: Camera Frame → Alert Decision (per-frame)")

    # Left to Right pipeline
    steps = [
        ("📷\nCamera\nCapture", ACCENT_BLUE),
        ("🔧\nPre-\nProcess", ACCENT_CYAN),
        ("🔫\nWeapon\nDetect", ACCENT_RED),
        ("⚡\nViolence\nDetect", ACCENT_ORANGE),
        ("👤\nFace\nRecognize", ACCENT_GREEN),
        ("🚨\nAlert\nEngine", ACCENT_YELLOW),
        ("📊\nDashboard\n+ DB", ACCENT_PURPLE),
    ]

    y = Inches(2.2)
    x_start = Inches(0.3)
    box_w = Inches(1.15)
    gap = Inches(0.2)

    for i, (label, color) in enumerate(steps):
        x = x_start + i * (box_w + gap)
        add_rounded_rect(slide2, x, y, box_w, Inches(1.2),
                         label, color,
                         TEXT_WHITE if color != ACCENT_YELLOW else BG_DARK,
                         10, True)
        if i < len(steps) - 1:
            add_arrow(slide2, x + box_w, y + Inches(0.6),
                      x + box_w + gap, y + Inches(0.6), color)

    # Timing annotation
    add_text_box(slide2, Inches(0.5), Inches(3.7), Inches(9), Inches(0.3),
                 "⏱  Pipeline processes at ~30 FPS  |  Violence detection runs every 3 frames to save CPU  |  "
                 "Alert debounced every 5s",
                 10, TEXT_GRAY, False, PP_ALIGN.CENTER)

    # Parallel threads diagram
    add_text_box(slide2, Inches(0.5), Inches(4.2), Inches(9), Inches(0.3),
                 "Threading Model:", 14, TEXT_WHITE, True)

    threads = [
        ("Thread A: Camera Capture", "Ring buffer (deque), 30 FPS target, auto-fallback to synthetic", ACCENT_BLUE),
        ("Thread B: Inference Loop", "Pre-process → Weapon + Violence + Face → Alert → Annotate → DB Log", ACCENT_GREEN),
        ("Thread C: Flask Server", "MJPEG stream, REST API, Jinja2 rendering, CORS-enabled", ACCENT_PURPLE),
    ]
    y = Inches(4.55)
    for title, desc, color in threads:
        add_rounded_rect(slide2, Inches(0.5), y, Inches(2.5), Inches(0.35),
                         title, color, TEXT_WHITE, 9, True)
        add_text_box(slide2, Inches(3.2), y, Inches(6.5), Inches(0.35),
                     desc, 9, TEXT_GRAY, False)
        y += Inches(0.42)


def build_component_diagram_slide(prs):
    """Slides 9 & 10: Component Diagram (UML-style)"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_section_header(slide, "04", "Component Diagram",
                       "UML Component Diagram – Module Dependencies")

    # ── Component boxes with interfaces ──
    # Row 1: Flask App
    add_rounded_rect(slide, Inches(3.5), Inches(1.3), Inches(2.5), Inches(0.7),
                     "«component»\ncms.py (Flask App)", ACCENT_BLUE, TEXT_WHITE, 10, True)

    # Row 2: Three core modules
    add_rounded_rect(slide, Inches(0.3), Inches(2.6), Inches(2.2), Inches(0.7),
                     "«component»\ncamera.py", ACCENT_CYAN, TEXT_WHITE, 10, True)

    add_rounded_rect(slide, Inches(3.5), Inches(2.6), Inches(2.5), Inches(0.7),
                     "«component»\ninference.py", ACCENT_GREEN, TEXT_WHITE, 10, True)

    add_rounded_rect(slide, Inches(7.0), Inches(2.6), Inches(2.2), Inches(0.7),
                     "«component»\ndatabase.py", ACCENT_PURPLE, TEXT_WHITE, 10, True)

    # Row 3: Algorithm modules
    add_rounded_rect(slide, Inches(0.3), Inches(4.0), Inches(1.8), Inches(0.7),
                     "«component»\npreprocess.py", ACCENT_BLUE, TEXT_WHITE, 9, True)

    add_rounded_rect(slide, Inches(2.3), Inches(4.0), Inches(2.0), Inches(0.7),
                     "«component»\nweapon_detection.py", ACCENT_RED, TEXT_WHITE, 9, True)

    add_rounded_rect(slide, Inches(4.5), Inches(4.0), Inches(2.2), Inches(0.7),
                     "«component»\nviolence_detection.py", ACCENT_ORANGE, TEXT_WHITE, 9, True)

    add_rounded_rect(slide, Inches(6.9), Inches(4.0), Inches(2.3), Inches(0.7),
                     "«component»\nface_recognition.py", ACCENT_GREEN, TEXT_WHITE, 9, True)

    # Row 4: Alert Engine
    add_rounded_rect(slide, Inches(3.5), Inches(5.3), Inches(2.5), Inches(0.7),
                     "«component»\nalert_engine.py", ACCENT_RED, TEXT_WHITE, 10, True)

    # Dependencies (arrows)
    # cms -> inference
    add_arrow(slide, Inches(4.75), Inches(2.0), Inches(4.75), Inches(2.6), ACCENT_BLUE)
    # cms -> camera
    add_arrow(slide, Inches(3.5), Inches(1.8), Inches(2.5), Inches(2.6), ACCENT_BLUE)
    # cms -> database
    add_arrow(slide, Inches(6.0), Inches(1.8), Inches(7.0), Inches(2.6), ACCENT_BLUE)

    # inference -> algorithms
    add_arrow(slide, Inches(3.5), Inches(3.3), Inches(1.2), Inches(4.0), ACCENT_GREEN)
    add_arrow(slide, Inches(4.0), Inches(3.3), Inches(3.3), Inches(4.0), ACCENT_GREEN)
    add_arrow(slide, Inches(5.0), Inches(3.3), Inches(5.6), Inches(4.0), ACCENT_GREEN)
    add_arrow(slide, Inches(6.0), Inches(3.3), Inches(8.05), Inches(4.0), ACCENT_GREEN)

    # algorithms -> alert engine
    add_arrow(slide, Inches(3.3), Inches(4.7), Inches(4.0), Inches(5.3), ACCENT_RED)
    add_arrow(slide, Inches(5.6), Inches(4.7), Inches(5.5), Inches(5.3), ACCENT_RED)
    add_arrow(slide, Inches(8.0), Inches(4.7), Inches(6.0), Inches(5.3), ACCENT_RED)

    # ── Slide 10: Component descriptions ──
    slide2 = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide2)
    add_section_header(slide2, "04", "Component Diagram – Interfaces",
                       "Key Interfaces & Responsibilities")

    components = [
        ("cms.py", "Flask application server. Routes, API endpoints, MJPEG streaming, training orchestration.",
         "Interfaces: /api/status, /api/alerts, /api/suspects, /api/train, /video_feed", ACCENT_BLUE),
        ("inference.py", "Parallel inference pipeline. Reads frames, runs all 4 algorithms, "
         "produces annotated FrameResult.", "Interfaces: start(), stop(), get_latest(), reload_face_recognizer()", ACCENT_GREEN),
        ("camera.py", "Threaded camera capture with ring buffer & synthetic fallback.",
         "Interfaces: start(), stop(), read() → np.ndarray, fps, using_fallback", ACCENT_CYAN),
        ("database.py", "SQLite DAL with WAL mode. Tables: suspects, alerts, detections, training_jobs.",
         "Interfaces: init_db(), log_alert(), get_recent_alerts(), add_suspect()", ACCENT_PURPLE),
        ("alert_engine.py", "Algorithm 5 – multi-condition Boolean logic tree. Maps detector outputs to 4 alert levels.",
         "Interfaces: build_alert_context(), evaluate_alert() → AlertResult", ACCENT_RED),
    ]

    y = Inches(1.2)
    for name, desc, iface, color in components:
        add_rounded_rect(slide2, Inches(0.5), y, Inches(1.5), Inches(0.55),
                         name, color, TEXT_WHITE, 10, True)
        add_text_box(slide2, Inches(2.2), y - Inches(0.02), Inches(7.3), Inches(0.3),
                     desc, 10, TEXT_LIGHT, False)
        add_text_box(slide2, Inches(2.2), y + Inches(0.27), Inches(7.3), Inches(0.25),
                     iface, 9, TEXT_GRAY, False, PP_ALIGN.LEFT, "Consolas")
        y += Inches(0.7)


def build_deployment_diagram_slide(prs):
    """Slides 11 & 12: Deployment Diagram"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_section_header(slide, "05", "Deployment Diagram",
                       "Docker-Containerized Deployment Architecture")

    # ── Host Machine ──
    host_box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.3), Inches(1.3),
        Inches(9.4), Inches(5.5)
    )
    host_box.fill.solid()
    host_box.fill.fore_color.rgb = RGBColor(0x12, 0x15, 0x1E)
    host_box.line.color.rgb = ACCENT_BLUE
    host_box.line.width = Pt(2)
    # Host label
    add_text_box(slide, Inches(0.5), Inches(1.35), Inches(3), Inches(0.3),
                 "«device»  Host Machine (Windows/Linux)", 11, ACCENT_BLUE, True,
                 font_name="Consolas")

    # ── Docker Container ──
    docker_box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(1.85),
        Inches(5.5), Inches(4.7)
    )
    docker_box.fill.solid()
    docker_box.fill.fore_color.rgb = RGBColor(0x0E, 0x12, 0x1A)
    docker_box.line.color.rgb = ACCENT_CYAN
    docker_box.line.width = Pt(2)
    docker_box.line.dash_style = 2  # dashed
    add_text_box(slide, Inches(0.8), Inches(1.9), Inches(3), Inches(0.3),
                 "«container»  Docker (python:3.10-slim)", 10, ACCENT_CYAN, True,
                 font_name="Consolas")

    # Nodes inside Docker
    nodes = [
        ("Flask Server\n:5000", Inches(0.9), Inches(2.4), ACCENT_BLUE),
        ("Inference\nPipeline", Inches(3.0), Inches(2.4), ACCENT_GREEN),
        ("Camera\nStream", Inches(0.9), Inches(3.4), ACCENT_CYAN),
        ("YOLOv5\nEngine", Inches(3.0), Inches(3.4), ACCENT_RED),
        ("MobileNetV2\nEngine", Inches(0.9), Inches(4.3), ACCENT_ORANGE),
        ("LBPH Face\nRecognizer", Inches(3.0), Inches(4.3), ACCENT_GREEN),
        ("Alert Engine\n(Algorithm 5)", Inches(0.9), Inches(5.2), ACCENT_YELLOW),
        ("SQLite DB\n(WAL mode)", Inches(3.0), Inches(5.2), ACCENT_PURPLE),
    ]

    for label, x, y, color in nodes:
        add_rounded_rect(slide, x, y, Inches(1.9), Inches(0.7),
                         label, BG_CARD, color, 9, True)

    # ── External elements (right side) ──
    # Webcam / RTSP
    add_rounded_rect(slide, Inches(6.5), Inches(2.0), Inches(2.8), Inches(0.65),
                     "«device»\nWebcam / RTSP Camera", BG_CARD, ACCENT_CYAN, 10, True)
    add_arrow(slide, Inches(6.5), Inches(2.3), Inches(6.1), Inches(2.7), ACCENT_CYAN)

    # Browser
    add_rounded_rect(slide, Inches(6.5), Inches(3.0), Inches(2.8), Inches(0.65),
                     "«client»\nWeb Browser", BG_CARD, ACCENT_BLUE, 10, True)
    add_arrow(slide, Inches(6.5), Inches(3.3), Inches(6.1), Inches(2.6), ACCENT_BLUE)

    # Model files
    add_rounded_rect(slide, Inches(6.5), Inches(4.0), Inches(2.8), Inches(1.0),
                     "«artifact»\nweapon.pt\nviolence_model.pt\nface_recognizer.yml\nface_labels.json",
                     BG_CARD, ACCENT_ORANGE, 8, False)
    add_arrow(slide, Inches(6.5), Inches(4.5), Inches(6.1), Inches(4.6), ACCENT_ORANGE)

    # Logs volume
    add_rounded_rect(slide, Inches(6.5), Inches(5.3), Inches(2.8), Inches(0.6),
                     "«volume»\nlogs/ + cms.db", BG_CARD, ACCENT_PURPLE, 9, True)
    add_arrow(slide, Inches(6.5), Inches(5.6), Inches(6.1), Inches(5.5), ACCENT_PURPLE)

    # ── Slide 12: Deployment Details ──
    slide2 = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide2)
    add_section_header(slide2, "05", "Deployment Diagram – Specifications",
                       "Infrastructure & Configuration Details")

    specs = [
        ("Docker Base Image", "python:3.10-slim with OpenCV system deps (libgl1, libglib2, ffmpeg)", ACCENT_CYAN),
        ("Exposed Port", "5000 (Flask HTTP + MJPEG stream)", ACCENT_BLUE),
        ("Compute", "CPU inference (auto GPU via CUDA if available), 3 daemon threads", ACCENT_GREEN),
        ("Storage", "SQLite with WAL journaling, model files (~50MB), log rotation", ACCENT_PURPLE),
        ("Networking", "CORS-enabled REST API, MJPEG multipart stream at /video_feed", ACCENT_ORANGE),
        ("Resilience", "Camera auto-fallback to synthetic feed, model hot-reload, debounced DB writes", ACCENT_RED),
    ]

    y = Inches(1.3)
    for label, desc, color in specs:
        add_rounded_rect(slide2, Inches(0.5), y, Inches(2.2), Inches(0.5),
                         label, color, TEXT_WHITE, 10, True)
        add_text_box(slide2, Inches(2.9), y + Inches(0.05), Inches(6.6), Inches(0.45),
                     desc, 12, TEXT_LIGHT, False)
        y += Inches(0.65)

    # Dockerfile snippet
    add_text_box(slide2, Inches(0.5), Inches(5.3), Inches(3), Inches(0.3),
                 "Dockerfile Summary:", 12, TEXT_WHITE, True)

    docker_code = (
        "FROM python:3.10-slim\n"
        "RUN apt-get install libgl1 ffmpeg v4l-utils\n"
        "COPY requirements.txt . && pip install -r requirements.txt\n"
        "COPY . .\n"
        "EXPOSE 5000\n"
        "CMD [\"python\", \"cms.py\"]"
    )
    code_box = slide2.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(5.6),
        Inches(9), Inches(1.5)
    )
    code_box.fill.solid()
    code_box.fill.fore_color.rgb = RGBColor(0x0A, 0x0D, 0x14)
    code_box.line.color.rgb = ACCENT_CYAN
    code_box.line.width = Pt(1)
    tf = code_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = docker_code
    p.font.size = Pt(10)
    p.font.color.rgb = ACCENT_GREEN
    p.font.name = "Consolas"


def build_np_completeness_slides(prs):
    """Slides 13 & 14: NP-Completeness Analysis"""
    # ── Slide 13: Problem Identification ──
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_section_header(slide, "06", "NP-Completeness Analysis",
                       "Computational Complexity of Crime Monitoring Sub-Problems")

    # Problem cards
    problems = [
        ("Multi-Object Detection\n(Weapon + Face + Violence)",
         "Equivalent to SUBSET COVER: selecting optimal subset of detection "
         "templates that maximizes recall while minimizing false positives. "
         "With N objects × M templates → NP-hard combinatorial search.",
         "NP-Hard", ACCENT_RED),
        ("Alert State Evaluation\n(5 Boolean variables)",
         "Algorithm 5 evaluates 2⁵ = 32 possible states across {WD, FD, Fl, ABD, IPETO}. "
         "Currently solved in O(1) via priority-ordered Boolean tree. "
         "Generalizing to N sensors → NP-complete SAT problem.",
         "P (fixed)", ACCENT_GREEN),
        ("Face Matching\n(1-to-N Identification)",
         "Comparing a query face against N enrolled suspects. "
         "Naive: O(N). With k LBPH features, feature comparison is O(k·N). "
         "Scales to Set Cover when matching across multiple cameras.",
         "O(k·N)", ACCENT_ORANGE),
        ("Training Optimization\n(Hyperparameter Tuning)",
         "Finding optimal {lr, epochs, batch_size, augmentation} across "
         "continuous parameter space. Full grid search is O(p^d) – "
         "exponential in number of dimensions. Equivalent to NP-hard optimization.",
         "NP-Hard", ACCENT_RED),
    ]

    y = Inches(1.25)
    for title, desc, badge, color in problems:
        # Title + badge
        add_rounded_rect(slide, Inches(0.4), y, Inches(2.6), Inches(0.55),
                         title, BG_CARD, color, 9, True)
        add_rounded_rect(slide, Inches(8.3), y + Inches(0.05), Inches(1.1), Inches(0.35),
                         badge, color,
                         TEXT_WHITE if color != ACCENT_YELLOW else BG_DARK, 9, True)
        # Description
        desc_box = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(3.15), y,
            Inches(5.0), Inches(0.55)
        )
        desc_box.fill.solid()
        desc_box.fill.fore_color.rgb = BG_CARD
        desc_box.line.color.rgb = BORDER_DIM
        desc_box.line.width = Pt(1)
        tf = desc_box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = desc
        p.font.size = Pt(8)
        p.font.color.rgb = TEXT_LIGHT
        p.font.name = "Calibri"
        y += Inches(0.7)

    # Complexity hierarchy
    add_text_box(slide, Inches(0.5), Inches(4.15), Inches(9), Inches(0.3),
                 "Complexity Hierarchy:   P ⊆ NP ⊆ NP-Hard ⊆ NP-Complete", 13,
                 ACCENT_CYAN, True, PP_ALIGN.CENTER, "Consolas")

    # Classification boxes
    classes = [
        ("P", "Alert evaluation\n(O(1) Boolean tree)", ACCENT_GREEN),
        ("O(k·N)", "LBPH face matching\n(linear scan)", ACCENT_BLUE),
        ("NP-Hard", "Multi-object detection\nHyperparameter tuning", ACCENT_RED),
    ]
    x = Inches(1.0)
    for cls, desc, color in classes:
        add_rounded_rect(slide, x, Inches(4.6), Inches(0.8), Inches(0.5),
                         cls, color, TEXT_WHITE, 11, True)
        add_text_box(slide, x - Inches(0.2), Inches(5.15), Inches(1.3), Inches(0.6),
                     desc, 8, TEXT_GRAY, False, PP_ALIGN.CENTER)
        x += Inches(3.5)

    # ── Slide 14: Approximation Strategies ──
    slide2 = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide2)
    add_section_header(slide2, "06", "NP-Completeness – Approximation Strategies",
                       "How CMS Handles NP-Hard Problems in Real-Time")

    strategies = [
        ("1. Pre-Trained Transfer Learning",
         "Instead of searching the full parameter space, CMS uses pre-trained backbones "
         "(YOLOv5s on COCO, MobileNetV2 on ImageNet) and fine-tunes only the last layers. "
         "This reduces the hyperparameter search space exponentially.",
         "Reduces O(p^d) → O(p^2) for fine-tuning only", ACCENT_BLUE),
        ("2. Greedy Heuristic Alert Logic",
         "Algorithm 5 uses a priority-ordered evaluation tree (Danger → Caution → Warning → Observe) "
         "instead of evaluating all 2⁵ = 32 possible states. First matching rule is selected, "
         "providing O(1) evaluation in the worst case.",
         "Reduces O(2^n) → O(1) greedy evaluation", ACCENT_GREEN),
        ("3. Frame Subsampling",
         "Violence detection runs every 3rd frame (SKIP_VIOLENCE_FRAMES=3), reducing computation "
         "by 67%. This is a classic approximation: trade accuracy for polynomial-time guarantee.",
         "Reduces computation by 67% with negligible accuracy loss", ACCENT_ORANGE),
        ("4. LBPH Histogram Indexing",
         "Face recognition uses Local Binary Pattern Histograms which pre-compute feature vectors. "
         "Runtime matching is O(k·N) instead of O(pixel²·N), where k = grid_x × grid_y = 64.",
         "Reduces O(pixel²·N) → O(64·N) via histogram features", ACCENT_PURPLE),
        ("5. Confidence Thresholding",
         "Weapon detection uses conf_thresh=0.45, face matching uses LBPH distance < 65. "
         "These thresholds act as early-exit pruning, avoiding exhaustive classification.",
         "Early-exit pruning reduces average-case complexity", ACCENT_RED),
    ]

    y = Inches(1.2)
    for title, desc, complexity, color in strategies:
        # Strategy title
        add_rounded_rect(slide2, Inches(0.4), y, Inches(3.0), Inches(0.3),
                         title, color, TEXT_WHITE, 10, True)
        # Description
        add_text_box(slide2, Inches(0.5), y + Inches(0.32), Inches(7.5), Inches(0.4),
                     desc, 9, TEXT_LIGHT, False)
        # Complexity badge
        add_text_box(slide2, Inches(0.5), y + Inches(0.72), Inches(9), Inches(0.2),
                     f"→ {complexity}", 8, color, True, font_name="Consolas")
        y += Inches(1.0)


def build_summary_slide(prs):
    """Slide 15: Summary"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)

    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0),
                                  Inches(10), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT_BLUE
    bar.line.fill.background()

    add_text_box(slide, Inches(1), Inches(1.5), Inches(8), Inches(0.6),
                 "Summary", 36, TEXT_WHITE, True, PP_ALIGN.CENTER)

    add_line(slide, Inches(3), Inches(2.15), Inches(7), Inches(2.15), ACCENT_BLUE, 3)

    summary_items = [
        ("Process Model", "Incremental development with 5 deliverable increments", ACCENT_BLUE),
        ("Mathematical Model", "4 detection algorithms + 1 alert engine with formal equations", ACCENT_CYAN),
        ("Architecture", "3-tier layered architecture with parallel inference pipeline", ACCENT_GREEN),
        ("Components", "8 modular components with well-defined interfaces", ACCENT_PURPLE),
        ("Deployment", "Docker-containerized, CPU/GPU inference, auto-fallback resilience", ACCENT_ORANGE),
        ("NP-Completeness", "NP-hard sub-problems solved via transfer learning & heuristic approximation", ACCENT_RED),
    ]

    y = Inches(2.5)
    for title, desc, color in summary_items:
        add_rounded_rect(slide, Inches(1.2), y, Inches(2.0), Inches(0.4),
                         title, color, TEXT_WHITE, 11, True)
        add_text_box(slide, Inches(3.5), y + Inches(0.02), Inches(5.5), Inches(0.4),
                     desc, 12, TEXT_LIGHT, False)
        y += Inches(0.55)

    add_text_box(slide, Inches(1), Inches(6.0), Inches(8), Inches(0.5),
                 "Thank You", 28, ACCENT_CYAN, True, PP_ALIGN.CENTER)

    # Bottom bar
    bar2 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(7.44),
                                   Inches(10), Inches(0.06))
    bar2.fill.solid()
    bar2.fill.fore_color.rgb = ACCENT_BLUE
    bar2.line.fill.background()


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def generate_ppt():
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)

    print("[PPT] Building slides...")

    build_title_slide(prs)           # 1
    build_agenda_slide(prs)          # 2
    build_process_model_slide(prs)   # 3, 4
    build_mathematical_model_slides(prs)  # 5, 6
    build_architectural_model_slides(prs) # 7, 8
    build_component_diagram_slide(prs)    # 9, 10
    build_deployment_diagram_slide(prs)   # 11, 12
    build_np_completeness_slides(prs)     # 13, 14
    build_summary_slide(prs)         # 15

    output_path = os.path.join(os.path.dirname(__file__), "CMS_Project_Review.pptx")
    prs.save(output_path)
    print(f"[PPT] DONE - Saved: {output_path}")
    print(f"[PPT] Total slides: {len(prs.slides)}")
    return output_path


if __name__ == "__main__":
    generate_ppt()
