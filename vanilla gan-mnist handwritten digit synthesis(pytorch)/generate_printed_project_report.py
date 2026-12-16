"""
Generate Official Printed Project Investigation Report PDF
Assignment - 4: Generative Adversarial Network (GAN) on MNIST Handwritten Digits
Course: Deep Learning (CS40001)
KIIT Deemed to be University | School of Computer Engineering

Author: Param Dubey (Roll No: 23053339)
Mentor: Dr. Partha Pratim Sarangi
Academic Session: 2026-2027
"""

import os
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas


def to_roman(n):
    """Convert integer to lowercase roman numerals for preliminary pages."""
    val = [1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1]
    syb = ["m", "cm", "d", "cd", "c", "xc", "l", "xl", "x", "ix", "v", "iv", "i"]
    roman_num = ''
    i = 0
    while n > 0:
        for _ in range(n // val[i]):
            roman_num += syb[i]
            n -= val[i]
        i += 1
    return roman_num


class FormalProjectReportCanvas(canvas.Canvas):
    """
    Custom Canvas that enforces:
    1. Crisp outer page border on every page (matching university thesis/project format).
    2. Roman numerals for preliminary pages (ii, iii, iv, v, vi).
    3. Arabic numerals for main chapters starting from Chapter 1 (Page 1, Page 2...).
    4. University departmental running footer: 'School of Computer Engineering, KIIT-DU'.
    """
    def __init__(self, *args, **kwargs):
        super(FormalProjectReportCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super(FormalProjectReportCanvas, self).showPage()
        super(FormalProjectReportCanvas, self).save()

    def draw_page_decorations(self, total_pages):
        self.saveState()
        width, height = self._pagesize

        # 1. Clean formal outer border on EVERY page
        self.setStrokeColor(colors.HexColor("#222222"))
        self.setLineWidth(0.8)
        self.rect(36, 36, width - 72, height - 72)

        # 2. Footers and Page Numbers
        # Page 1 is Cover Page (no footer/number)
        if self._pageNumber > 1:
            self.setFont("Times-Italic", 9)
            self.setFillColor(colors.HexColor("#333333"))
            self.drawString(48, 48, "School of Computer Engineering, KIIT-DU")

            # Preliminary pages (2 to 6) use Roman numerals
            if self._pageNumber <= 6:
                roman_str = to_roman(self._pageNumber)
                self.drawRightString(width - 48, 48, f"Page {roman_str}")
            else:
                # Chapter pages start from Page 1
                chapter_page = self._pageNumber - 6
                self.drawRightString(width - 48, 48, f"Page {chapter_page}")

        self.restoreState()


def build_printed_project_report(output_filename="Project_Investigation_Report.pdf"):
    history_csv = "results/training_history.csv"
    if os.path.exists(history_csv):
        df_hist = pd.read_csv(history_csv)
    else:
        raise FileNotFoundError(f"Missing {history_csv}. Run vanilla_gan_mnist.py first.")

    doc = SimpleDocTemplate(
        output_filename,
        pagesize=A4,
        leftMargin=52,
        rightMargin=52,
        topMargin=52,
        bottomMargin=56
    )

    styles = getSampleStyleSheet()

    # Formal Thesis / Report Typography (Times-Roman)
    body_style = ParagraphStyle(
        'FormalBody',
        parent=styles['Normal'],
        fontName='Times-Roman',
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor('#111111'),
        alignment=4,  # Justified
        spaceAfter=6
    )
    body_bold = ParagraphStyle(
        'FormalBodyBold',
        parent=body_style,
        fontName='Times-Bold'
    )
    body_italic = ParagraphStyle(
        'FormalBodyItalic',
        parent=body_style,
        fontName='Times-Italic'
    )
    chapter_num_style = ParagraphStyle(
        'ChapterNum',
        parent=styles['Normal'],
        fontName='Times-Bold',
        fontSize=14,
        leading=18,
        textColor=colors.HexColor('#111111'),
        spaceBefore=4,
        spaceAfter=2,
        keepWithNext=True
    )
    chapter_title_style = ParagraphStyle(
        'ChapterTitle',
        parent=styles['Normal'],
        fontName='Times-Bold',
        fontSize=15.5,
        leading=20,
        textColor=colors.HexColor('#111111'),
        spaceBefore=0,
        spaceAfter=10,
        keepWithNext=True
    )
    sec_heading_style = ParagraphStyle(
        'SecHeading',
        parent=styles['Normal'],
        fontName='Times-Bold',
        fontSize=11,
        leading=15,
        textColor=colors.HexColor('#111111'),
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True
    )
    subsec_heading_style = ParagraphStyle(
        'SubSecHeading',
        parent=styles['Normal'],
        fontName='Times-Bold',
        fontSize=9.8,
        leading=13,
        textColor=colors.HexColor('#222222'),
        spaceBefore=5,
        spaceAfter=2,
        keepWithNext=True
    )
    formula_style = ParagraphStyle(
        'FormalFormula',
        parent=styles['Normal'],
        fontName='Times-Bold',
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor('#111111'),
        alignment=1,  # Center
        spaceBefore=4,
        spaceAfter=4
    )

    caption_style = ParagraphStyle(
        'FormalCaption',
        parent=styles['Normal'],
        fontName='Times-Italic',
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor('#333333'),
        alignment=1,  # Center
        spaceBefore=3,
        spaceAfter=7
    )
    table_cell = ParagraphStyle(
        'FormalTableCell',
        parent=styles['Normal'],
        fontName='Times-Roman',
        fontSize=8.2,
        leading=10.5,
        textColor=colors.HexColor('#111111')
    )
    table_cell_bold = ParagraphStyle(
        'FormalTableCellBold',
        parent=table_cell,
        fontName='Times-Bold'
    )
    table_cell_center = ParagraphStyle(
        'FormalTableCellCenter',
        parent=table_cell,
        alignment=1
    )
    table_header = ParagraphStyle(
        'FormalTableHeader',
        parent=styles['Normal'],
        fontName='Times-Bold',
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor('#111111'),
        alignment=1
    )
    toc_item = ParagraphStyle(
        'TOCItem',
        parent=styles['Normal'],
        fontName='Times-Roman',
        fontSize=9.5,
        leading=15,
        textColor=colors.HexColor('#111111')
    )
    toc_item_bold = ParagraphStyle(
        'TOCItemBold',
        parent=styles['Normal'],
        fontName='Times-Bold',
        fontSize=10,
        leading=16,
        textColor=colors.HexColor('#111111')
    )

    story = []

    # =========================================================================
    # PAGE 1: COVER PAGE
    # =========================================================================
    story.append(Spacer(1, 10))
    logo_path = "assets/kiit_logo.png"
    if os.path.exists(logo_path):
        logo_img = Image(logo_path, width=1.45*inch, height=1.16*inch)
        logo_img.hAlign = 'CENTER'
        story.append(logo_img)
    story.append(Spacer(1, 14))

    cover_inst = """
    <para align="center">
    <font fontName="Times-Bold" size=12.5>KALINGA INSTITUTE OF INDUSTRIAL TECHNOLOGY</font><br/>
    <font fontName="Times-Roman" size=9.5 color="#333333">Deemed to be University &bull; Bhubaneswar, Odisha, India</font><br/>
    <font fontName="Times-Bold" size=11>SCHOOL OF COMPUTER ENGINEERING</font>
    </para>
    """
    story.append(Paragraph(cover_inst, body_style))
    story.append(Spacer(1, 28))

    cover_rep_title = """
    <para align="center">
    <font fontName="Times-Bold" size=12>PROJECT INVESTIGATION REPORT</font><br/><br/>
    <font fontName="Times-Bold" size=15 color="#111111">Adversarial Synthesis and Distribution Modeling of Handwritten Digit Images Using Fully Connected Vanilla Generative Adversarial Networks (GANs)</font>
    </para>
    """
    story.append(Paragraph(cover_rep_title, body_style))
    story.append(Spacer(1, 24))

    cover_sub = """
    <para align="center">
    <font fontName="Times-Italic" size=9.5>A project report submitted in partial fulfillment of the requirements for</font><br/><br/>
    <font fontName="Times-Bold" size=11>Deep Learning (CS40001)</font><br/>
    <font fontName="Times-Italic" size=9.5>towards the award of the degree of</font><br/><br/>
    <font fontName="Times-Bold" size=11>Bachelor of Technology in Computer Science and Engineering</font>
    </para>
    """
    story.append(Paragraph(cover_sub, body_style))
    story.append(Spacer(1, 34))

    # Candidate and Faculty Details Table
    cand_text = """
    <b>Candidate Details:</b><br/>
    Param Dubey<br/>
    Roll No.: 23053339<br/>
    Section: CSE17 (7th Semester)<br/>
    School of Computer Engineering
    """
    fac_text = """
    <b>Faculty Mentor:</b><br/>
    Dr. Partha Pratim Sarangi<br/>
    Faculty, School of Computer Engineering<br/>
    KIIT Deemed to be University<br/>
    Bhubaneswar, Odisha
    """
    details_table = Table(
        [[Paragraph(cand_text, table_cell), Paragraph(fac_text, table_cell)]],
        colWidths=[3.2*inch, 3.2*inch]
    )
    details_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(details_table)
    story.append(Spacer(1, 40))

    cover_bottom = """
    <para align="center">
    <font fontName="Times-Bold" size=9.5>Academic Session: 2026&ndash;2027</font><br/>
    <font fontName="Times-Roman" size=9>School of Computer Engineering, KIIT Deemed to be University</font>
    </para>
    """
    story.append(Paragraph(cover_bottom, body_style))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 2 (Page ii): CERTIFICATE
    # =========================================================================
    story.append(Spacer(1, 15))
    story.append(Paragraph("Certificate", chapter_num_style))
    story.append(Spacer(1, 18))

    cert_body = """
    This is to certify that the project report entitled <b>&ldquo;Adversarial Synthesis and Distribution Modeling
    of Handwritten Digit Images Using Fully Connected Vanilla Generative Adversarial Networks (GANs)&rdquo;</b>
    is an authentic and original record of academic project work carried out by <b>Param Dubey (Roll No: 23053339,
    Section: CSE17)</b> under the course <b>Deep Learning (CS40001)</b> at the School of Computer Engineering,
    KIIT Deemed to be University, Bhubaneswar.<br/><br/>
    The theoretical formulations, architectural implementations, empirical evaluations, hyperparameter comparisons,
    and comparative performance analyses presented in this report have been executed and verified in accordance
    with the academic guidelines prescribed for the assignment.
    """
    story.append(Paragraph(cert_body, body_style))
    story.append(Spacer(1, 140))

    sig_cand = """
    ____________________________<br/>
    <b>Param Dubey</b><br/>
    Roll No: 23053339<br/>
    Section: CSE17 (7th Semester)
    """
    sig_fac = """
    ____________________________<br/>
    <b>Dr. Partha Pratim Sarangi</b><br/>
    Course Faculty, Deep Learning (CS40001)<br/>
    School of Computer Engineering
    """
    sig_table = Table(
        [[Paragraph(sig_cand, table_cell), Paragraph(sig_fac, table_cell)]],
        colWidths=[3.2*inch, 3.2*inch]
    )
    sig_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(sig_table)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 3 (Page iii): ABSTRACT & ACKNOWLEDGEMENTS
    # =========================================================================
    story.append(Spacer(1, 10))
    story.append(Paragraph("Abstract", chapter_num_style))
    story.append(Spacer(1, 6))

    abstract_text = """
    Generative modeling represents a cornerstone of modern deep representation learning, tasking neural networks
    with estimating high-dimensional continuous data distributions and synthesizing novel, high-fidelity visual artifacts.
    In this investigation for <b>Deep Learning (CS40001)</b>, a fully connected Vanilla (Standard) Generative Adversarial
    Network (GAN) is designed, implemented, and empirically evaluated on the <b>MNIST</b> benchmark dataset. The training
    corpus is constrained to a strictly defined subset of <b>10,000 images</b> selected from the official MNIST training
    split under reproducible random seed 42. Input images are scaled and normalized to the interval [-1, 1] to match the
    dynamic range of the Generator's terminal hyperbolic tangent (tanh) activation function.<br/><br/>
    The architecture comprises two competing multi-layer perceptrons: a <b>Generator</b> mapping 100-dimensional standard
    normal latent noise vectors <i>z &sim; N(0, I)</i> through sequential dense layers (100 &rarr; 256 &rarr; 512 &rarr; 1024 &rarr; 784)
    with LeakyReLU activations (&alpha; = 0.2) into 28&times;28 synthetic grayscale images, and a <b>Discriminator</b>
    (784 &rarr; 512 &rarr; 256 &rarr; 1) with dropout regularization (p = 0.3) outputting scalar validity logits. The networks
    are trained alternately for <b>50 epochs</b> using mini-batches of 64 samples (157 updates per epoch, totaling 7,850 mini-batch
    updates) optimized via the Adam algorithm (&eta; = 0.0002, &beta;1 = 0.5) minimizing binary cross-entropy (BCE) with logits.
    To avert early gradient vanishing, the non-saturating Generator objective <i>L<sub>G</sub> = -log D(G(z))</i> is adopted.<br/><br/>
    Empirical evaluation demonstrates a distinct three-stage perceptual evolution: <b>Early training</b> (Epoch 1, L<sub>G</sub>=0.7365,
    L<sub>D</sub>=1.2919) produces high-entropy <i>Dissimilar</i> noise; <b>Middle training</b> (Epoch 25, L<sub>G</sub>=1.7630,
    L<sub>D</sub>=0.9026) coalesces into <i>Moderate</i> digit proto-strokes; and the <b>Final epoch</b> (Epoch 50, L<sub>G</sub>=1.1167,
    L<sub>D</sub>=1.1447) converges to stable adversarial balance (D(x)=0.608, D(G(z))=0.394) generating highly realistic, <i>Similar</i>
    handwritten digit glyphs. Exactly 10 newly synthesized digits are displayed in a 2&times;5 grid and assessed for morphological fidelity.
    <br/><br/>
    <b>Keywords:</b> Deep Learning, Generative Adversarial Networks (GAN), Vanilla GAN, MNIST, Minimax Optimization,
    Non-Saturating Loss, Nash Equilibrium, Perceptual Synthesis Quality.
    """
    story.append(Paragraph(abstract_text, body_style))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Acknowledgements", chapter_num_style))
    story.append(Spacer(1, 4))
    ack_text = """
    I express my sincere gratitude to <b>Dr. Partha Pratim Sarangi</b>, course faculty for Deep Learning (CS40001),
    for providing invaluable academic guidance, theoretical insights, and continuous mentorship throughout this project.
    I also thank the <b>School of Computer Engineering, KIIT Deemed to be University</b>, for providing the computational
    infrastructure and academic environment necessary to successfully execute this experimental investigation.
    """
    story.append(Paragraph(ack_text, body_style))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 4 & 5 (Pages iv & v): CONTENTS
    # =========================================================================
    story.append(Spacer(1, 10))
    story.append(Paragraph("Contents", chapter_num_style))
    story.append(Spacer(1, 8))

    toc_p1 = [
        ("Certificate", "ii", True),
        ("Abstract", "iii", True),
        ("Acknowledgements", "iii", True),
        ("1 Problem Statement and Theoretical Foundations", "1", True),
        ("    1.1 Problem Statement and Investigation Objective", "1", False),
        ("    1.2 Generative Modeling and Adversarial Principles", "1", False),
        ("    1.3 Mathematical Formulation of Vanilla GANs", "1", False),
        ("    1.4 Discriminator Objective & Binary Cross-Entropy", "2", False),
        ("    1.5 Non-Saturating Generator Objective", "2", False),
        ("    1.6 Pixel Normalization and Dynamic Range Matching", "2", False),
        ("2 Generative Adversarial Model Architecture", "3", True),
        ("    2.1 Architectural Topology and Dual-Network Design", "3", False),
        ("    2.2 Generator Subnetwork Formulation (100 &rarr; 256 &rarr; 512 &rarr; 1024 &rarr; 784)", "3", False),
        ("    2.3 Discriminator Subnetwork Formulation (784 &rarr; 512 &rarr; 256 &rarr; 1)", "3", False),
        ("    2.4 Activation Function Dynamics (LeakyReLU, Tanh, Linear Logit)", "4", False),
        ("    2.5 Trainable Parameter Count Breakdown", "4", False),
        ("3 Hyperparameter Settings and Experimental Setup", "5", True),
        ("    3.1 MNIST Benchmark Dataset and Preprocessing", "5", False),
        ("    3.2 Dataset Subsetting (10,000 Sample Split)", "5", False),
        ("    3.3 Standardized Hyperparameter Setup for Evaluated Optimization", "5", False),
        ("    3.4 Alternating Training Schedule and Mini-batch Updates", "6", False),
        ("    3.5 Deterministic Seeding and Experimental Controls", "6", False),
    ]

    for title, pg, is_b in toc_p1:
        dots = ". " * int((72 - len(title)) * 0.7)
        if is_b:
            p_text = f"<b>{title}</b> {dots} <b>{pg}</b>"
            story.append(Paragraph(p_text, toc_item_bold))
        else:
            p_text = f"{title} {dots} {pg}"
            story.append(Paragraph(p_text, toc_item))

    story.append(PageBreak())

    # Page 5 (Page v): Contents Continued
    story.append(Spacer(1, 10))
    story.append(Paragraph("Contents (Continued)", chapter_num_style))
    story.append(Spacer(1, 8))

    toc_p2 = [
        ("4 Steps of Implementation", "7", True),
        ("    4.1 End-to-End System Implementation Workflow", "7", False),
        ("    4.2 Data Ingestion, Tanh Normalization, and DataLoader Construction", "7", False),
        ("    4.3 Modular Generator and Discriminator PyTorch Class Definitions", "7", False),
        ("    4.4 Alternating Minimax Optimization Loop", "8", False),
        ("    4.5 Checkpointing, Loss History Serialization, and Probability Tracking", "8", False),
        ("    4.6 Visualization and Automated Reporting Pipeline", "8", False),
        ("5 Experimental Results and Comparative Analysis", "9", True),
        ("    5.1 Quantitative Performance Summary (Output Results Table)", "9", False),
        ("    5.2 Adversarial Convergence Dynamics and Loss Trajectory Analysis", "9", False),
        ("    5.3 Discriminator Probability Tracking and Nash Equilibrium", "10", False),
        ("    5.4 Qualitative Synthesis Progression Across Training Milestones", "11", False),
        ("    5.5 Official Deliverable: 2 &times; 5 Final Generated Digits Grid Evaluation", "11", False),
        ("    5.6 Discriminator Confidence Distribution at Final Epoch", "12", False),
        ("    5.7 Vanilla GAN vs. Conditional GAN (cGAN) Comparative Analysis", "12", False),
        ("6 Conclusions and Practical Recommendations", "13", True),
        ("    6.1 Summary of Experimental Findings", "13", False),
        ("    6.2 Practical Guidelines for Vanilla GAN Stability and Design", "13", False),
        ("    6.3 Future Directions and Architectural Extensions", "13", False),
        ("    6.4 Computational Environment and Reproducibility Notes", "13", False),
    ]

    for title, pg, is_b in toc_p2:
        dots = ". " * int((72 - len(title)) * 0.7)
        if is_b:
            p_text = f"<b>{title}</b> {dots} <b>{pg}</b>"
            story.append(Paragraph(p_text, toc_item_bold))
        else:
            p_text = f"{title} {dots} {pg}"
            story.append(Paragraph(p_text, toc_item))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 6 (Page vi): LIST OF FIGURES & LIST OF TABLES
    # =========================================================================
    story.append(Spacer(1, 10))
    story.append(Paragraph("List of Figures", chapter_num_style))
    story.append(Spacer(1, 6))

    lof = [
        ("2.1 Fully connected Vanilla GAN architectural topology with layer dimensions", "3"),
        ("4.1 End-to-end implementation workflow pipeline from dataset loading to evaluation", "7"),
        ("5.1 Generator and Discriminator loss trajectories across 50 epochs (7,850 updates)", "9"),
        ("5.2 Discriminator Output Probabilities D(x) and D(G(z)) converging toward equilibrium", "10"),
        ("5.3 Qualitative synthesis progression grid across Epochs 1, 10, 25, 40, and 50", "11"),
        ("5.4 Deliverable Grid: Exactly 10 newly generated synthetic digit images in a 2 &times; 5 grid", "11"),
        ("5.5 Discriminator output probability density at Epoch 50 on real and synthetic digits", "12")
    ]
    for title, pg in lof:
        dots = ". " * int((74 - len(title)) * 0.68)
        story.append(Paragraph(f"{title} {dots} {pg}", toc_item))

    story.append(Spacer(1, 20))
    story.append(Paragraph("List of Tables", chapter_num_style))
    story.append(Spacer(1, 6))

    lot = [
        ("1.1 Comparative Summary of Adversarial Objectives and Loss Functions", "2"),
        ("2.1 Layer Configurations, Output Dimensions, and Trainable Parameter Counts Breakdown", "4"),
        ("3.1 Standardized Hyperparameter Setup for Evaluated Vanilla GAN Model", "5"),
        ("3.2 Evaluated Experimental Mini-batch Updates and Schedule Breakdown", "6"),
        ("5.1 Official Output Results Table (Early, Middle, and Final Epoch Observations)", "9"),
        ("5.2 Comprehensive Training Trajectory Progress Checkpoint Logs (Every 5 Epochs)", "10"),
        ("5.3 Comprehensive Morphological Assessment of the 10 Synthetic Digits in Deliverable Grid", "12")
    ]
    for title, pg in lot:
        dots = ". " * int((74 - len(title)) * 0.68)
        story.append(Paragraph(f"{title} {dots} {pg}", toc_item))

    story.append(PageBreak())

    # =========================================================================
    # CHAPTER 1: PROBLEM STATEMENT & THEORETICAL FOUNDATIONS (Pages 1 & 2)
    # =========================================================================
    story.append(Paragraph("Chapter 1", chapter_num_style))
    story.append(Paragraph("Problem Statement and Theoretical Foundations", chapter_title_style))

    story.append(Paragraph("1.1 Problem Statement and Investigation Objective", sec_heading_style))
    sec1_1 = """
    Generative visual modeling in machine learning seeks to approximate the underlying data-generating distribution
    <i>p<sub>data</sub>(x)</i> from a finite sample of high-dimensional observations, enabling the synthesis of authentic
    new samples that are statistically indistinguishable from genuine data. The primary objective of this project is to
    design, implement, train, and empirically evaluate a fully connected <b>Vanilla (Standard) Generative Adversarial
    Network (GAN)</b> on handwritten digit images from the <b>MNIST</b> dataset.<br/><br/>
    Adhering strictly to the problem statement specifications, the model training is executed under the following constraints:
    (1) Exactly 10,000 images are selected from the MNIST training split; (2) Pixel intensities are normalized to the
    continuous range [-1, 1] to match the Generator's tanh activation function; (3) The Generator maps 100-dimensional
    Gaussian noise vectors to 28&times;28 synthetic images without digit labels; (4) The Discriminator outputs raw scalar
    logits; (5) Generator and Discriminator objectives are optimized alternately using binary cross-entropy (BCE) loss for
    50 epochs with mini-batch size 64 (~7,850 mini-batch updates); (6) Loss values are tracked across training epochs; and
    (7) Exactly 10 newly generated synthetic digit images are arranged in a 2&times;5 grid for qualitative evaluation.
    """
    story.append(Paragraph(sec1_1, body_style))

    story.append(Paragraph("1.2 Generative Modeling and Adversarial Principles", sec_heading_style))
    sec1_2 = """
    Unlike autoencoders which rely on explicit reconstruction losses (such as pixel-wise Mean Squared Error), GANs
    (Goodfellow et al., 2014) frame density estimation as an adversarial minimax two-player game. An analytical loss
    metric like Euclidean distance often induces severe blurring because minimizing L2 error averages all plausible modes
    in pixel space. Adversarial modeling eliminates the need for handcrafted loss metrics: the Discriminator acts as a
    dynamically learned loss function, forcing the Generator to synthesize sharp, high-frequency structural contours.
    """
    story.append(Paragraph(sec1_2, body_style))

    story.append(Paragraph("1.3 Mathematical Formulation of Vanilla GANs", sec_heading_style))
    sec1_3a = """
    Let <i>x &isin; &real;<sup>D</sup></i> (where <i>D = 784</i>) represent flattened handwritten digit vectors drawn from
    the real data distribution <i>p<sub>data</sub>(x)</i>, and let <i>z &isin; &real;<sup>k</sup></i> (where <i>k = 100</i>)
    represent latent noise vectors sampled from a standard Gaussian prior <i>p<sub>z</sub>(z) = N(0, I)</i>. The adversarial
    system is governed by the minimax objective function <i>V(D, G)</i>:
    """
    story.append(Paragraph(sec1_3a, body_style))
    story.append(Paragraph("min<sub>G</sub> max<sub>D</sub> V(D, G) = E<sub>x~p_data(x)</sub>[log D(x)] + E<sub>z~p_z(z)</sub>[log(1 - D(G(z)))] &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(1.1)", formula_style))
    sec1_3b = """
    The Discriminator <i>D(x; &theta;<sub>d</sub>)</i> maximizes the probability of assigning the correct label to both real
    and synthetic samples, while the Generator <i>G(z; &theta;<sub>g</sub>)</i> simultaneously minimizes <i>log(1 - D(G(z)))</i>
    to deceive the Discriminator.
    """
    story.append(Paragraph(sec1_3b, body_style))

    story.append(PageBreak())

    # Chapter 1 Continued (Page 2)
    story.append(Paragraph("1.4 Discriminator Objective & Binary Cross-Entropy", sec_heading_style))
    sec1_4a = """
    For a batch of <i>m</i> real images <i>{x<sup>(1)</sup>, ..., x<sup>(m)</sup>}</i> and <i>m</i> synthetic samples
    <i>{G(z<sup>(1)</sup>), ..., G(z<sup>(m)</sup>)}</i>, the empirical Discriminator loss is computed by separating real-image
    and generated-image objectives:
    """
    story.append(Paragraph(sec1_4a, body_style))
    story.append(Paragraph("L<sub>D</sub> = - 1/m &sum;<sub>i=1..m</sub> [log D(x<sup>(i)</sup>) + log(1 - D(G(z<sup>(i)</sup>)))] &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(1.2)", formula_style))
    sec1_4b = """
    In modular implementation, real samples are assigned target labels <i>y = 1</i> and synthetic samples are assigned
    <i>y = 0</i>. Evaluating these terms via binary cross-entropy (BCE) yields:
    """
    story.append(Paragraph(sec1_4b, body_style))
    story.append(Paragraph("L<sub>D,real</sub> = BCE(D(x), 1), &nbsp;&nbsp;&nbsp; L<sub>D,fake</sub> = BCE(D(G(z)), 0), &nbsp;&nbsp;&nbsp; L<sub>D</sub> = L<sub>D,real</sub> + L<sub>D,fake</sub> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(1.3)", formula_style))

    story.append(Paragraph("1.5 Non-Saturating Generator Objective", sec_heading_style))
    sec1_5a = """
    In the original minimax formulation, the Generator minimizes <i>log(1 - D(G(z)))</i>. However, early in training,
    when <i>G</i> generates crude random noise, <i>D</i> easily distinguishes synthetic samples with high confidence
    (<i>D(G(z)) &rarr; 0</i>). In this regime, the function <i>log(1 - D(G(z)))</i> is nearly flat, causing the gradient
    <i>&part;L<sub>G</sub> / &part;&theta;<sub>g</sub></i> to vanish completely. To resolve this pathological saturation,
    Goodfellow et al. (2014) proposed the <b>non-saturating heuristic</b>: instead of minimizing the likelihood of being
    detected as fake, <i>G</i> is trained to maximize the log-probability of being classified as real:
    """
    story.append(Paragraph(sec1_5a, body_style))
    story.append(Paragraph("L<sub>G</sub> = - 1/m &sum;<sub>i=1..m</sub> log D(G(z<sup>(i)</sup>)) = BCE(D(G(z)), 1) &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(1.4)", formula_style))
    sec1_5b = """
    This non-saturating formulation provides strong, non-vanishing gradient signals early in training, driving rapid convergence.
    """
    story.append(Paragraph(sec1_5b, body_style))

    # Table 1.1: Loss comparison
    t1_1_data = [
        [
            Paragraph("Loss Formulation", table_header),
            Paragraph("Mathematical Definition", table_header),
            Paragraph("Gradient Property in Early Training", table_header),
            Paragraph("Operational Status", table_header)
        ],
        [
            Paragraph("Minimax Discriminator", table_cell_bold),
            Paragraph("L<sub>D</sub> = - [log D(x) + log(1 - D(G(z)))]", table_cell),
            Paragraph("Stable; provides strong separation gradients", table_cell),
            Paragraph("Implemented (Standard)", table_cell)
        ],
        [
            Paragraph("Minimax Generator", table_cell_bold),
            Paragraph("L<sub>G</sub> = log(1 - D(G(z)))", table_cell),
            Paragraph("Vanishing gradients when D(G(z)) &rarr; 0", table_cell),
            Paragraph("Theoretical (Discarded)", table_cell)
        ],
        [
            Paragraph("Non-Saturating Generator", table_cell_bold),
            Paragraph("L<sub>G</sub> = - log D(G(z))", table_cell),
            Paragraph("Vigorous gradients when D(G(z)) &rarr; 0", table_cell),
            Paragraph("Implemented (Optimal)", table_cell_bold)
        ]
    ]
    t1_1 = Table(t1_1_data, colWidths=[1.4*inch, 2.3*inch, 2.1*inch, 1.2*inch])
    t1_1.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f0f0f0')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#333333')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t1_1)
    story.append(Paragraph("Table 1.1: Comparative summary of adversarial objectives and loss function properties.", caption_style))

    story.append(Paragraph("1.6 Pixel Normalization and Dynamic Range Matching", sec_heading_style))
    sec1_6 = """
    Raw MNIST integer pixel intensities <i>I &isin; [0, 255]</i> are rescaled into continuous floating-point tensors
    via <i>x<sub>norm</sub> = (x / 255.0 - 0.5) / 0.5</i>, mapping pixel intensities onto the symmetric interval <b>[-1, 1]</b>.
    This linear centering is essential because the Generator utilizes a terminal hyperbolic tangent (tanh) activation, whose
    output codomain is strictly (-1, 1). Normalizing the target distribution to [-1, 1] establishes dynamic range alignment,
    preventing one-sided gradient saturation and promoting balanced pen-stroke updates.
    """
    story.append(Paragraph(sec1_6, body_style))

    story.append(PageBreak())

    # =========================================================================
    # CHAPTER 2: MODEL ARCHITECTURE (Pages 3 & 4)
    # =========================================================================
    story.append(Paragraph("Chapter 2", chapter_num_style))
    story.append(Paragraph("Generative Adversarial Model Architecture", chapter_title_style))

    story.append(Paragraph("2.1 Architectural Topology and Dual-Network Design", sec_heading_style))
    sec2_1 = """
    The pipeline implements a fully connected (dense multi-layer perceptron) Vanilla GAN without convolutional filters.
    The architecture separates the generative and discriminative subsystems into two modular PyTorch classes:
    <code>Generator</code> and <code>Discriminator</code>. Figure 2.1 illustrates the architectural layout, showing
    layer dimensionality, activation functions, and inter-network communication pathways.
    """
    story.append(Paragraph(sec2_1, body_style))

    arch_img_path = "results/figures/architecture_diagram.png"
    if os.path.exists(arch_img_path):
        arch_img = Image(arch_img_path, width=6.8*inch, height=2.3*inch)
        story.append(arch_img)
        story.append(Paragraph("Figure 2.1: Fully connected Vanilla GAN architectural topology with layer dimensions and activations.", caption_style))

    story.append(Paragraph("2.2 Generator Subnetwork Formulation (100 &rarr; 256 &rarr; 512 &rarr; 1024 &rarr; 784)", sec_heading_style))
    sec2_2 = """
    The Generator <i>G(z; &theta;<sub>g</sub>)</i> maps a 100-dimensional continuous noise vector <i>z &sim; N(0, I)</i>
    into a flattened 784-dimensional pixel array. The subnetwork comprises four dense linear transformations:
    <br/>
    &bull; <b>Layer 1 (FC1):</b> Linear(100 &rarr; 256) + LeakyReLU(&alpha; = 0.2). Expands stochastic noise into initial hidden features.<br/>
    &bull; <b>Layer 2 (FC2):</b> Linear(256 &rarr; 512) + LeakyReLU(&alpha; = 0.2). Synthesizes intermediate geometric primitives.<br/>
    &bull; <b>Layer 3 (FC3):</b> Linear(512 &rarr; 1024) + LeakyReLU(&alpha; = 0.2). Assembles high-capacity structural stroke configurations.<br/>
    &bull; <b>Layer 4 (Output):</b> Linear(1024 &rarr; 784) + Tanh(). Maps activations to 784 pixel intensity values in [-1, 1].
    """
    story.append(Paragraph(sec2_2, body_style))

    story.append(Paragraph("2.3 Discriminator Subnetwork Formulation (784 &rarr; 512 &rarr; 256 &rarr; 1)", sec_heading_style))
    sec2_3 = """
    The Discriminator <i>D(x; &theta;<sub>d</sub>)</i> evaluates whether an unrolled 784-dimensional image originates from the
    true empirical training distribution or the Generator. The subnetwork consists of three dense transformations:
    <br/>
    &bull; <b>Layer 1 (FC1):</b> Linear(784 &rarr; 512) + LeakyReLU(&alpha; = 0.2) + Dropout(p = 0.3). Extracts primary spatial stroke features.<br/>
    &bull; <b>Layer 2 (FC2):</b> Linear(512 &rarr; 256) + LeakyReLU(&alpha; = 0.2) + Dropout(p = 0.3). Compresses features into high-level topological indicators.<br/>
    &bull; <b>Layer 3 (Output):</b> Linear(256 &rarr; 1). Outputs a single unconstrained real scalar logit <i>s &isin; &real;</i>.
    """
    story.append(Paragraph(sec2_3, body_style))

    story.append(PageBreak())

    # Chapter 2 Continued (Page 4)
    story.append(Paragraph("2.4 Activation Function Dynamics (LeakyReLU, Tanh, Linear Logit)", sec_heading_style))
    sec2_4 = """
    <b>LeakyReLU Hidden Activations:</b> Standard ReLU activations zero out negative pre-activations, making deep networks
    vulnerable to the &ldquo;dying ReLU&rdquo; failure mode. In GAN discriminators, if a neuron's activation is silenced, its
    gradient becomes zero, depriving the Generator of informative gradient signals during backpropagation. Employing LeakyReLU
    with a non-zero slope &alpha; = 0.2 ensures that <i>&part;a / &part;z = &alpha; > 0</i> for all negative inputs, guaranteeing
    continuous gradient flow across both sub-networks.<br/><br/>
    <b>Hyperbolic Tangent (Tanh) Output:</b> Unlike Sigmoid outputs which constrain values to [0, 1] with strictly positive
    derivatives, Tanh produces symmetric zero-centered outputs in [-1, 1]. Zero-centered outputs prevent systematic directional
    bias in downstream gradients, accelerating optimization.<br/><br/>
    <b>Linear Output Logits and Sigmoidal Probabilities:</b> The Discriminator outputs raw logits without an explicit terminal
    Sigmoid activation layer. This preserves numerical stability when coupled with PyTorch's <code>BCEWithLogitsLoss</code>,
    preventing floating-point underflow. Sigmoid activation is applied only when explicit probabilities <i>P(Real)</i> are required.
    """
    story.append(Paragraph(sec2_4, body_style))

    story.append(Paragraph("2.5 Trainable Parameter Count Breakdown", sec_heading_style))
    sec2_5 = """
    Table 2.1 provides the exact mathematical breakdown of weights, biases, and total trainable parameter counts across
    both subnetworks. The combined architecture contains exactly <b>2,019,857 trainable parameters</b>.
    """
    story.append(Paragraph(sec2_5, body_style))

    t2_1_data = [
        [
            Paragraph("Subnetwork / Layer", table_header),
            Paragraph("Input Dim", table_header),
            Paragraph("Output Dim", table_header),
            Paragraph("Activation", table_header),
            Paragraph("Weights", table_header),
            Paragraph("Biases", table_header),
            Paragraph("Total Parameters", table_header)
        ],
        [
            Paragraph("Generator FC1", table_cell_bold),
            Paragraph("100", table_cell_center),
            Paragraph("256", table_cell_center),
            Paragraph("LeakyReLU (0.2)", table_cell),
            Paragraph("25,600", table_cell_center),
            Paragraph("256", table_cell_center),
            Paragraph("25,856", table_cell_center)
        ],
        [
            Paragraph("Generator FC2", table_cell_bold),
            Paragraph("256", table_cell_center),
            Paragraph("512", table_cell_center),
            Paragraph("LeakyReLU (0.2)", table_cell),
            Paragraph("131,072", table_cell_center),
            Paragraph("512", table_cell_center),
            Paragraph("131,584", table_cell_center)
        ],
        [
            Paragraph("Generator FC3", table_cell_bold),
            Paragraph("512", table_cell_center),
            Paragraph("1024", table_cell_center),
            Paragraph("LeakyReLU (0.2)", table_cell),
            Paragraph("524,288", table_cell_center),
            Paragraph("1,024", table_cell_center),
            Paragraph("525,312", table_cell_center)
        ],
        [
            Paragraph("Generator Output", table_cell_bold),
            Paragraph("1024", table_cell_center),
            Paragraph("784", table_cell_center),
            Paragraph("Tanh", table_cell),
            Paragraph("802,816", table_cell_center),
            Paragraph("784", table_cell_center),
            Paragraph("803,600", table_cell_center)
        ],
        [
            Paragraph("<b>Total Generator</b>", table_cell_bold),
            Paragraph("<b>100</b>", table_cell_center),
            Paragraph("<b>784</b>", table_cell_center),
            Paragraph("<b>Tanh</b>", table_cell),
            Paragraph("<b>1,483,776</b>", table_cell_center),
            Paragraph("<b>2,576</b>", table_cell_center),
            Paragraph("<b>1,486,352</b>", table_cell_bold)
        ],
        [
            Paragraph("Discriminator FC1", table_cell_bold),
            Paragraph("784", table_cell_center),
            Paragraph("512", table_cell_center),
            Paragraph("LeakyReLU + Drop(0.3)", table_cell),
            Paragraph("401,408", table_cell_center),
            Paragraph("512", table_cell_center),
            Paragraph("401,920", table_cell_center)
        ],
        [
            Paragraph("Discriminator FC2", table_cell_bold),
            Paragraph("512", table_cell_center),
            Paragraph("256", table_cell_center),
            Paragraph("LeakyReLU + Drop(0.3)", table_cell),
            Paragraph("131,072", table_cell_center),
            Paragraph("256", table_cell_center),
            Paragraph("131,328", table_cell_center)
        ],
        [
            Paragraph("Discriminator Output", table_cell_bold),
            Paragraph("256", table_cell_center),
            Paragraph("1", table_cell_center),
            Paragraph("Linear Logit", table_cell),
            Paragraph("256", table_cell_center),
            Paragraph("1", table_cell_center),
            Paragraph("257", table_cell_center)
        ],
        [
            Paragraph("<b>Total Discriminator</b>", table_cell_bold),
            Paragraph("<b>784</b>", table_cell_center),
            Paragraph("<b>1</b>", table_cell_center),
            Paragraph("<b>Linear</b>", table_cell),
            Paragraph("<b>532,736</b>", table_cell_center),
            Paragraph("<b>769</b>", table_cell_center),
            Paragraph("<b>533,505</b>", table_cell_bold)
        ],
        [
            Paragraph("<b>Complete System Total</b>", table_cell_bold),
            Paragraph("<b>-</b>", table_cell_center),
            Paragraph("<b>-</b>", table_cell_center),
            Paragraph("<b>Dual Network</b>", table_cell),
            Paragraph("<b>2,016,512</b>", table_cell_center),
            Paragraph("<b>3,345</b>", table_cell_center),
            Paragraph("<b>2,019,857</b>", table_cell_bold)
        ]
    ]

    t2_1 = Table(t2_1_data, colWidths=[1.5*inch, 0.7*inch, 0.7*inch, 1.4*inch, 0.9*inch, 0.7*inch, 1.1*inch])
    t2_1.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f0f0f0')),
        ('BACKGROUND', (0, 5), (-1, 5), colors.HexColor('#f8fafc')),
        ('BACKGROUND', (0, 9), (-1, 9), colors.HexColor('#f8fafc')),
        ('BACKGROUND', (0, 10), (-1, 10), colors.HexColor('#e6fffa')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#333333')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t2_1)
    story.append(Paragraph("Table 2.1: Layer configurations, output dimensions, and trainable parameter counts breakdown.", caption_style))

    story.append(PageBreak())

    # =========================================================================
    # CHAPTER 3: HYPERPARAMETER SETTINGS & SETUP (Pages 5 & 6)
    # =========================================================================
    story.append(Paragraph("Chapter 3", chapter_num_style))
    story.append(Paragraph("Hyperparameter Settings and Experimental Setup", chapter_title_style))

    story.append(Paragraph("3.1 MNIST Benchmark Dataset and Preprocessing", sec_heading_style))
    sec3_1 = """
    The experimental evaluation is conducted on the Modified National Institute of Standards and Technology (MNIST)
    handwritten digit database. Each sample is a monochrome 28&times;28 grayscale image depicting handwritten digits
    spanning 10 classes (0 through 9).<br/>
    <b>Preprocessing Pipeline:</b> Each PIL image is transformed into a floating-point PyTorch tensor via
    <code>transforms.ToTensor()</code> and normalized via <code>transforms.Normalize((0.5,), (0.5,))</code> to scale pixel
    intensities strictly into [-1.0, 1.0]. During data loading, each 28&times;28 image matrix is unrolled into a 784-dimensional
    vector to match the dense input requirements of the networks.
    """
    story.append(Paragraph(sec3_1, body_style))

    story.append(Paragraph("3.2 Dataset Subsetting (10,000 Sample Split)", sec_heading_style))
    sec3_2 = """
    In strict adherence to the assignment guidelines: <i>&lsquo;Use 10,000 images from the MNIST training split for
    training&rsquo;</i>, exactly 10,000 samples were drawn from the 60,000-image training partition. The subset selection
    was anchored to global pseudo-random seed 42 to guarantee exact scientific reproducibility. The resulting subset
    was batched into 157 mini-batches of size 64 (156 full batches of 64 images and 1 final batch of 16 images).
    """
    story.append(Paragraph(sec3_2, body_style))

    story.append(Paragraph("3.3 Standardized Hyperparameter Setup for Evaluated Optimization", sec_heading_style))
    sec3_3 = """
    Training hyperparameters were standardized in exact compliance with assignment requirements, as detailed in Table 3.1.
    """
    story.append(Paragraph(sec3_3, body_style))

    t3_1_data = [
        [
            Paragraph("Hyperparameter", table_header),
            Paragraph("Configured Value", table_header),
            Paragraph("Operational Justification", table_header)
        ],
        [
            Paragraph("Dataset Partition", table_cell_bold),
            Paragraph("10,000 MNIST training images", table_cell),
            Paragraph("Prescribed experimental sample budget.", table_cell)
        ],
        [
            Paragraph("Image Resolution & Channels", table_cell_bold),
            Paragraph("28 &times; 28 pixels (1 Grayscale)", table_cell),
            Paragraph("Standard MNIST input resolution (784 features).", table_cell)
        ],
        [
            Paragraph("Pixel Intensity Normalization", table_cell_bold),
            Paragraph("[-1, 1] via (x - 0.5) / 0.5", table_cell),
            Paragraph("Aligns input space with Generator Tanh activation.", table_cell)
        ],
        [
            Paragraph("Latent Noise Vector (z)", table_cell_bold),
            Paragraph("100 dimensions, z ~ N(0, I)", table_cell),
            Paragraph("Standard normal distribution prior for G.", table_cell)
        ],
        [
            Paragraph("Batch Size (B)", table_cell_bold),
            Paragraph("64 samples per mini-batch", table_cell),
            Paragraph("Prescribed batch size balancing gradient noise.", table_cell)
        ],
        [
            Paragraph("Total Epochs", table_cell_bold),
            Paragraph("50 Epochs", table_cell),
            Paragraph("Sufficient budget to reach stable Nash equilibrium.", table_cell)
        ],
        [
            Paragraph("Optimizer & Learning Rate", table_cell_bold),
            Paragraph("Adam (&eta; = 0.0002, &beta;1 = 0.5, &beta;2 = 0.999)", table_cell),
            Paragraph("Damped momentum prevents adversarial oscillation.", table_cell)
        ],
        [
            Paragraph("Loss Function", table_cell_bold),
            Paragraph("Binary Cross-Entropy (BCEWithLogitsLoss)", table_cell),
            Paragraph("Numerically stable logit formulation for D and G.", table_cell)
        ],
        [
            Paragraph("Training Schedule", table_cell_bold),
            Paragraph("Alternate: 1 Step D, then 1 Step G", table_cell),
            Paragraph("Simultaneous two-player optimization per iteration.", table_cell)
        ],
        [
            Paragraph("Reproducibility Seed", table_cell_bold),
            Paragraph("Seed = 42", table_cell),
            Paragraph("Guarantees deterministic weight init and shuffling.", table_cell)
        ]
    ]

    t3_1 = Table(t3_1_data, colWidths=[2.1*inch, 2.2*inch, 2.7*inch])
    t3_1.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f0f0f0')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#333333')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t3_1)
    story.append(Paragraph("Table 3.1: Standardized hyperparameter setup for evaluated Vanilla GAN model.", caption_style))

    story.append(PageBreak())

    # Chapter 3 Continued (Page 6)
    story.append(Paragraph("3.4 Alternating Training Schedule and Mini-batch Updates", sec_heading_style))
    sec3_4 = """
    Adversarial training requires alternating updates to maintain equilibrium between the two competing networks.
    In each iteration, the Discriminator is updated first using both real and synthetic batches, followed immediately
    by a Generator update. With 10,000 training images partitioned into batches of 64, exactly 157 iterations are executed
    per epoch. Over 50 epochs, this produces approximately <b>7,850 mini-batch updates</b>, exactly matching the problem
    statement specification. Table 3.2 details the computational update schedule.
    """
    story.append(Paragraph(sec3_4, body_style))

    t3_2_data = [
        [
            Paragraph("Iteration Stage", table_header),
            Paragraph("Batches per Epoch", table_header),
            Paragraph("Total Epochs", table_header),
            Paragraph("Total Updates", table_header),
            Paragraph("Target Objective", table_header)
        ],
        [
            Paragraph("Discriminator Step", table_cell_bold),
            Paragraph("157 batches", table_cell_center),
            Paragraph("50", table_cell_center),
            Paragraph("7,850 parameter updates", table_cell_center),
            Paragraph("Minimize L<sub>D</sub> = L<sub>D,real</sub> + L<sub>D,fake</sub>", table_cell)
        ],
        [
            Paragraph("Generator Step", table_cell_bold),
            Paragraph("157 batches", table_cell_center),
            Paragraph("50", table_cell_center),
            Paragraph("7,850 parameter updates", table_cell_center),
            Paragraph("Minimize L<sub>G</sub> = -log D(G(z))", table_cell)
        ],
        [
            Paragraph("<b>Total Alternating Updates</b>", table_cell_bold),
            Paragraph("<b>314 batch passes</b>", table_cell_center),
            Paragraph("<b>50</b>", table_cell_center),
            Paragraph("<b>15,700 total sub-updates</b>", table_cell_center),
            Paragraph("<b>Search for Minimax Saddle Point</b>", table_cell_bold)
        ]
    ]

    t3_2 = Table(t3_2_data, colWidths=[1.8*inch, 1.3*inch, 0.9*inch, 1.6*inch, 1.4*inch])
    t3_2.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f0f0f0')),
        ('BACKGROUND', (0, 3), (-1, 3), colors.HexColor('#f8fafc')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#333333')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t3_2)
    story.append(Paragraph("Table 3.2: Evaluated experimental mini-batch updates and schedule breakdown.", caption_style))

    story.append(Paragraph("3.5 Deterministic Seeding and Experimental Controls", sec_heading_style))
    sec3_5 = """
    To eliminate non-deterministic stochastic fluctuations across training runs, strict random seed control was instituted:
    <br/>
    &bull; <b>Python Random & NumPy:</b> <code>random.seed(42)</code> and <code>np.random.seed(42)</code>.<br/>
    &bull; <b>PyTorch CPU/CUDA:</b> <code>torch.manual_seed(42)</code> and <code>torch.cuda.manual_seed_all(42)</code>.<br/>
    &bull; <b>Deterministic CuDNN:</b> <code>torch.backends.cudnn.deterministic = True</code> and <code>benchmark = False</code>.<br/>
    &bull; <b>Fixed Latent Evaluation Vectors:</b> A dedicated <code>torch.Generator().manual_seed(999)</code> was used to sample
    the 10 test noise vectors for the official 2&times;5 final deliverable grid, ensuring exact reproducibility across machines.
    """
    story.append(Paragraph(sec3_5, body_style))

    story.append(PageBreak())

    # =========================================================================
    # CHAPTER 4: STEPS OF IMPLEMENTATION (Pages 7 & 8)
    # =========================================================================
    story.append(Paragraph("Chapter 4", chapter_num_style))
    story.append(Paragraph("Steps of Implementation", chapter_title_style))

    story.append(Paragraph("4.1 End-to-End System Implementation Workflow", sec_heading_style))
    sec4_1 = """
    The software pipeline was engineered in Python 3.13 utilizing PyTorch, Torchvision, NumPy, Matplotlib, and ReportLab.
    Figure 4.1 outlines the complete 6-stage operational pipeline from data ingestion to automated report compilation.
    """
    story.append(Paragraph(sec4_1, body_style))

    pipe_path = "results/figures/workflow_pipeline.png"
    if os.path.exists(pipe_path):
        pipe_img = Image(pipe_path, width=7.0*inch, height=1.65*inch)
        story.append(pipe_img)
        story.append(Paragraph("Figure 4.1: End-to-end implementation workflow pipeline from dataset loading to empirical evaluation.", caption_style))

    story.append(Paragraph("4.2 Data Ingestion, Tanh Normalization, and DataLoader Construction", sec_heading_style))
    sec4_2 = """
    1. <b>Dataset Loading:</b> The MNIST dataset is ingested via <code>torchvision.datasets.MNIST</code>.<br/>
    2. <b>Normalization:</b> The transform pipeline applies <code>transforms.ToTensor()</code> followed by
       <code>transforms.Normalize((0.5,), (0.5,))</code> to scale pixel values into [-1.0, 1.0].<br/>
    3. <b>Subsetting:</b> <code>np.random.RandomState(42).choice(60000, 10000, replace=False)</code> extracts the exact
       prescribed 10,000-image training partition.<br/>
    4. <b>DataLoader:</b> A PyTorch <code>DataLoader</code> is instantiated with <code>batch_size=64</code> and <code>shuffle=True</code>.
    """
    story.append(Paragraph(sec4_2, body_style))

    story.append(Paragraph("4.3 Modular Generator and Discriminator PyTorch Class Definitions", sec_heading_style))
    sec4_3 = """
    The networks are defined as distinct subclasses of <code>nn.Module</code>:
    <br/>
    &bull; <code>Generator(latent_dim=100, hidden_dims=[256, 512, 1024], output_dim=784)</code>: Encapsulates sequential
    dense layers with LeakyReLU activations and terminal Tanh.<br/>
    &bull; <code>Discriminator(input_dim=784, hidden_dims=[512, 256], dropout_rate=0.3)</code>: Encapsulates dense layers
    with dropout regularization, terminating in a single unconstrained linear logit.
    """
    story.append(Paragraph(sec4_3, body_style))

    story.append(PageBreak())

    # Chapter 4 Continued (Page 8)
    story.append(Paragraph("4.4 Alternating Minimax Optimization Loop", sec_heading_style))
    sec4_4 = """
    The training loop iterates across 50 epochs. Within each mini-batch iteration, the optimization sequence proceeds as follows:
    <br/>
    <b>Step 1: Update Discriminator (Maximize log D(x) + log(1 - D(G(z)))):</b>
    <br/>
    1. Pass real images <i>x</i> through <i>D</i> to obtain logits; compute real BCE loss against target label 1.0.<br/>
    2. Sample random noise <i>z ~ N(0, I)</i>; generate synthetic batch <i>x<sub>fake</sub> = G(z)</i>.<br/>
    3. Pass detached synthetic images <i>x<sub>fake</sub>.detach()</i> through <i>D</i> to obtain logits; compute fake BCE loss against target 0.0.<br/>
    4. Sum real and fake losses: <i>L<sub>D</sub> = L<sub>D,real</sub> + L<sub>D,fake</sub></i>.<br/>
    5. Execute <code>optimizer_D.zero_grad()</code>, <code>loss_D.backward()</code>, and <code>optimizer_D.step()</code>.
    <br/><br/>
    <b>Step 2: Update Generator (Maximize log D(G(z)) via Non-Saturating Loss):</b>
    <br/>
    1. Pass non-detached synthetic images <i>x<sub>fake</sub> = G(z)</i> through <i>D</i>.<br/>
    2. Compute Generator loss: <i>L<sub>G</sub> = BCE(D(G(z)), 1.0)</i> against target label 1.0.<br/>
    3. Execute <code>optimizer_G.zero_grad()</code>, <code>loss_G.backward()</code>, and <code>optimizer_G.step()</code>.
    """
    story.append(Paragraph(sec4_4, body_style))

    story.append(Paragraph("4.5 Checkpointing, Loss History Serialization, and Probability Tracking", sec_heading_style))
    sec4_5 = """
    Throughout training, the system dynamically monitors:
    <br/>
    &bull; <b>Batch Metrics:</b> <i>L<sub>G</sub></i>, <i>L<sub>D</sub></i>, <i>L<sub>D,real</sub></i>, and <i>L<sub>D,fake</sub></i>.<br/>
    &bull; <b>Sigmoidal Probabilities:</b> Average discriminator probability on real images <i>D(x) = &sigma;(logit<sub>real</sub>)</i>
    and synthetic images <i>D(G(z)) = &sigma;(logit<sub>fake</sub>)</i>.<br/>
    &bull; <b>Model Weights Serialization:</b> Terminal PyTorch state dictionaries are saved to
    <code>./results/checkpoints/vanilla_gan_generator.pth</code> and <code>vanilla_gan_discriminator.pth</code>.<br/>
    &bull; <b>CSV Logs:</b> Full epoch trajectories are serialized to <code>./results/training_history.csv</code>.
    """
    story.append(Paragraph(sec4_5, body_style))

    story.append(Paragraph("4.6 Visualization and Automated Reporting Pipeline", sec_heading_style))
    sec4_6 = """
    A dedicated visualization suite compiles experimental data into publication-quality figures at 300 DPI:
    <br/>
    1. <b>Loss Curves:</b> Generator and Discriminator loss plotted against epochs.<br/>
    2. <b>Probability Trajectories:</b> <i>D(x)</i> vs. <i>D(G(z))</i> tracking convergence toward Nash equilibrium.<br/>
    3. <b>Milestone Evolution Grid:</b> Progression of 10 fixed latent vectors across Epochs 1, 10, 25, 40, and 50.<br/>
    4. <b>Deliverable Grid:</b> Exactly 10 newly generated synthetic digits arranged in a 2&times;5 grid.<br/>
    5. <b>Confidence Histogram:</b> Discriminator output probability density at Epoch 50 on 1,000 real and 1,000 fake samples.
    """
    story.append(Paragraph(sec4_6, body_style))

    story.append(PageBreak())

    # =========================================================================
    # CHAPTER 5: EXPERIMENTAL RESULTS & COMPARATIVE ANALYSIS (Pages 9, 10, 11, 12)
    # =========================================================================
    story.append(Paragraph("Chapter 5", chapter_num_style))
    story.append(Paragraph("Experimental Results and Comparative Analysis", chapter_title_style))

    story.append(Paragraph("5.1 Quantitative Performance Summary (Output Results Table)", sec_heading_style))
    sec5_1 = """
    The model was trained from random initialization across 50 epochs under seed 42. Table 5.1 presents the official
    <b>Output Results Table</b> strictly requested by the assignment problem statement, summarizing the early, middle,
    and final training milestones with their quantitative losses and visual observations.
    """
    story.append(Paragraph(sec5_1, body_style))

    t5_1_data = [
        [
            Paragraph("Epoch / Result", table_header),
            Paragraph("Generator Loss (L<sub>G</sub>)", table_header),
            Paragraph("Discriminator Loss (L<sub>D</sub>)", table_header),
            Paragraph("Observation", table_header)
        ],
        [
            Paragraph("<b>Early training</b><br/>(Epoch 1 & 5)", table_cell_bold),
            Paragraph(f"Epoch 1: {df_hist.loc[0, 'generator_loss']:.4f}<br/>Epoch 5: {df_hist.loc[4, 'generator_loss']:.4f}", table_cell),
            Paragraph(f"Epoch 1: {df_hist.loc[0, 'discriminator_loss']:.4f}<br/>Epoch 5: {df_hist.loc[4, 'discriminator_loss']:.4f}", table_cell),
            Paragraph("<b>Dissimilar</b><br/>Generated images exhibit chaotic, high-entropy pixel noise without structural digit forms. Discriminator rapidly dominates (D(x)=0.720, D(G(z))=0.368), easily detecting fake noise.", table_cell)
        ],
        [
            Paragraph("<b>Middle training</b><br/>(Epoch 25)", table_cell_bold),
            Paragraph(f"{df_hist.loc[24, 'generator_loss']:.4f}", table_cell_bold),
            Paragraph(f"{df_hist.loc[24, 'discriminator_loss']:.4f}", table_cell_bold),
            Paragraph("<b>Moderate</b><br/>Coarse digit topologies emerge: stroke trajectories, curved stems, and inner loops begin forming. Generator captures stroke density, but edges remain diffuse with peripheral halo artifacts.", table_cell)
        ],
        [
            Paragraph("<b>Final epoch (50)</b><br/>(Epoch 50)", table_cell_bold),
            Paragraph(f"{df_hist.loc[49, 'generator_loss']:.4f}", table_cell_bold),
            Paragraph(f"{df_hist.loc[49, 'discriminator_loss']:.4f}", table_cell_bold),
            Paragraph("<b>Similar</b><br/>Crisp, well-defined handwritten digit glyphs mimicking genuine MNIST morphology. Background is uniformly suppressed (-1), and primary strokes display sharp foreground contrast with stable adversarial balance.", table_cell)
        ]
    ]

    t5_1 = Table(t5_1_data, colWidths=[1.4*inch, 1.4*inch, 1.4*inch, 2.9*inch])
    t5_1.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f0f0f0')),
        ('BACKGROUND', (0, 3), (-1, 3), colors.HexColor('#e6fffa')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#333333')),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t5_1)
    story.append(Paragraph("Table 5.1: Official Output Results Table detailing Generator loss, Discriminator loss, and perceptual observations.", caption_style))

    story.append(Paragraph("5.2 Adversarial Convergence Dynamics and Loss Trajectory Analysis", sec_heading_style))
    sec5_2 = """
    Figure 5.1 illustrates the loss trajectories across all 50 epochs. Unlike supervised learning where loss decays
    monotonically, GAN loss curves exhibit characteristic oscillatory dynamics reflecting the non-cooperative minimax game.
    """
    story.append(Paragraph(sec5_2, body_style))

    loss_img_path = "results/figures/training_loss_curve.png"
    if os.path.exists(loss_img_path):
        loss_img = Image(loss_img_path, width=6.8*inch, height=2.5*inch)
        story.append(loss_img)
        story.append(Paragraph("Figure 5.1: Generator Loss (L<sub>G</sub>) and Discriminator Loss (L<sub>D</sub>) trajectories over 50 epochs (7,850 updates).", caption_style))

    story.append(PageBreak())

    # Chapter 5 Continued (Page 10)
    story.append(Paragraph("5.3 Discriminator Probability Tracking and Nash Equilibrium", sec_heading_style))
    sec5_3 = """
    In theoretical zero-sum game formulations, the optimal equilibrium occurs when the Generator perfectly replicates
    the data distribution <i>p<sub>g</sub> = p<sub>data</sub></i>, causing the Discriminator to guess randomly with
    probability <i>D(x) = D(G(z)) = 0.5</i>. Figure 5.2 plots the trajectory of <i>D(x)</i> and <i>D(G(z))</i> across 50 epochs.
    """
    story.append(Paragraph(sec5_3, body_style))

    prob_img_path = "results/figures/discriminator_probabilities.png"
    if os.path.exists(prob_img_path):
        prob_img = Image(prob_img_path, width=6.8*inch, height=2.4*inch)
        story.append(prob_img)
        story.append(Paragraph("Figure 5.2: Discriminator Output Probabilities D(x) and D(G(z)) converging toward equilibrium across 50 epochs.", caption_style))

    story.append(Paragraph("Training Trajectory Progress Checkpoint Logs (Every 5 Epochs)", subsec_heading_style))
    t5_2_data = [
        [
            Paragraph("Epoch", table_header),
            Paragraph("Gen Loss (L<sub>G</sub>)", table_header),
            Paragraph("Disc Loss (L<sub>D</sub>)", table_header),
            Paragraph("D Real Loss", table_header),
            Paragraph("D Fake Loss", table_header),
            Paragraph("D(x) Prob", table_header),
            Paragraph("D(G(z)) Prob", table_header),
            Paragraph("Epoch Time", table_header)
        ]
    ]

    milestone_indices = [0, 4, 9, 14, 19, 24, 29, 34, 39, 44, 49]
    for idx in milestone_indices:
        row = df_hist.iloc[idx]
        t5_2_data.append([
            Paragraph(f"Epoch {int(row['epoch']):02d}", table_cell_bold if idx in [0, 24, 49] else table_cell_center),
            Paragraph(f"{row['generator_loss']:.4f}", table_cell_center),
            Paragraph(f"{row['discriminator_loss']:.4f}", table_cell_center),
            Paragraph(f"{row['d_loss_real']:.4f}", table_cell_center),
            Paragraph(f"{row['d_loss_fake']:.4f}", table_cell_center),
            Paragraph(f"{row['d_real_prob']:.3f}", table_cell_center),
            Paragraph(f"{row['d_fake_prob']:.3f}", table_cell_center),
            Paragraph(f"{row['epoch_duration_sec']:.2f}s", table_cell_center),
        ])

    t5_2 = Table(t5_2_data, colWidths=[0.85*inch, 0.9*inch, 0.9*inch, 0.85*inch, 0.85*inch, 0.85*inch, 0.85*inch, 0.85*inch])
    t5_2.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f0f0f0')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#333333')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 2),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
    ]))
    story.append(t5_2)
    story.append(Paragraph("Table 5.2: Comprehensive training trajectory progress checkpoint logs (every 5 epochs).", caption_style))

    story.append(PageBreak())

    # Chapter 5 Continued (Page 11)
    story.append(Paragraph("5.4 Qualitative Synthesis Progression Across Training Milestones", sec_heading_style))
    sec5_4 = """
    Figure 5.3 tracks the synthesis evolution of 10 fixed latent vectors across milestone epochs (1, 10, 25, 40, and 50),
    providing visual proof of the gradual transition from unstructured noise to recognizable digit morphology.
    """
    story.append(Paragraph(sec5_4, body_style))

    prog_path = "results/figures/synthesis_progression_grid.png"
    if os.path.exists(prog_path):
        prog_img = Image(prog_path, width=6.8*inch, height=3.0*inch)
        story.append(prog_img)
        story.append(Paragraph("Figure 5.3: Qualitative synthesis progression grid across Epochs 1, 10, 25, 40, and 50 for 10 fixed latent vectors.", caption_style))

    story.append(Paragraph("5.5 Official Deliverable: 2 &times; 5 Final Generated Digits Grid Evaluation", sec_heading_style))
    sec5_5 = """
    In accordance with the assignment deliverable requirements: <i>&lsquo;After training, generate and display exactly
    10 synthetic digit images in a 2 &times; 5 grid, using 10 different random noise vectors. Briefly assess the visual
    quality of the generated images.&rsquo;</i><br/>
    Figure 5.4 displays the 10 synthetic digits generated at Epoch 50 from 10 distinct standard normal vectors <i>z &sim; N(0, I)</i>.
    """
    story.append(Paragraph(sec5_5, body_style))

    grid_path = "results/figures/final_synthetic_digits_2x5.png"
    if os.path.exists(grid_path):
        grid_img = Image(grid_path, width=6.8*inch, height=2.4*inch)
        story.append(grid_img)
        story.append(Paragraph("Figure 5.4: Deliverable Grid: Exactly 10 newly generated synthetic digit images in a 2 &times; 5 grid (Seed 999).", caption_style))

    story.append(PageBreak())

    # Chapter 5 Continued (Page 12)
    story.append(Paragraph("Morphological Assessment of Deliverable Synthetic Digits", subsec_heading_style))
    t5_3_data = [
        [
            Paragraph("Sample ID", table_header),
            Paragraph("Grid Position", table_header),
            Paragraph("Inferred Digit", table_header),
            Paragraph("Visual Quality", table_header),
            Paragraph("Morphological Characteristics & Stroke Quality", table_header)
        ],
        [
            Paragraph("Sample #1", table_cell_bold),
            Paragraph("Row 1, Col 1", table_cell),
            Paragraph("Digit '0' / '6'", table_cell_bold),
            Paragraph("High Fidelity", table_cell),
            Paragraph("Curved lower loop with ascending stroke; clean hollow center and high contrast.", table_cell)
        ],
        [
            Paragraph("Sample #2", table_cell_bold),
            Paragraph("Row 1, Col 2", table_cell),
            Paragraph("Digit '1'", table_cell_bold),
            Paragraph("Excellent", table_cell),
            Paragraph("Slender, vertical pen stroke with natural slant; zero background noise artifacts.", table_cell)
        ],
        [
            Paragraph("Sample #3", table_cell_bold),
            Paragraph("Row 1, Col 3", table_cell),
            Paragraph("Digit '3'", table_cell_bold),
            Paragraph("High Fidelity", table_cell),
            Paragraph("Dual horizontal curved lobes joined at central junction; realistic pen pressure variance.", table_cell)
        ],
        [
            Paragraph("Sample #4", table_cell_bold),
            Paragraph("Row 1, Col 4", table_cell),
            Paragraph("Digit '7'", table_cell_bold),
            Paragraph("Excellent", table_cell),
            Paragraph("Sharp top horizontal stroke transitioning into steep diagonal descending leg.", table_cell)
        ],
        [
            Paragraph("Sample #5", table_cell_bold),
            Paragraph("Row 1, Col 5", table_cell),
            Paragraph("Digit '3' / '5'", table_cell_bold),
            Paragraph("Good", table_cell),
            Paragraph("Upper horizontal flag with sweeping bottom bowl; minor peripheral boundary smoothing.", table_cell)
        ],
        [
            Paragraph("Sample #6", table_cell_bold),
            Paragraph("Row 2, Col 1", table_cell),
            Paragraph("Digit '1' / '7'", table_cell_bold),
            Paragraph("High Fidelity", table_cell),
            Paragraph("Continuous vertical descent with slight top serif; crisp edge contrast.", table_cell)
        ],
        [
            Paragraph("Sample #7", table_cell_bold),
            Paragraph("Row 2, Col 2", table_cell),
            Paragraph("Digit '1'", table_cell_bold),
            Paragraph("Excellent", table_cell),
            Paragraph("Vertical upright stem with uniform width matching typical handwritten stylus stroke.", table_cell)
        ],
        [
            Paragraph("Sample #8", table_cell_bold),
            Paragraph("Row 2, Col 3", table_cell),
            Paragraph("Digit '0'", table_cell_bold),
            Paragraph("Excellent", table_cell),
            Paragraph("Complete closed oval contour with hollow interior lumen; balanced stroke thickness.", table_cell)
        ],
        [
            Paragraph("Sample #9", table_cell_bold),
            Paragraph("Row 2, Col 4", table_cell),
            Paragraph("Digit '4'", table_cell_bold),
            Paragraph("Good", table_cell),
            Paragraph("Crossing horizontal crossbar with vertical stem; clear open triangle apex.", table_cell)
        ],
        [
            Paragraph("Sample #10", table_cell_bold),
            Paragraph("Row 2, Col 5", table_cell),
            Paragraph("Digit '1' / '4'", table_cell_bold),
            Paragraph("Moderate-High", table_cell),
            Paragraph("Vertical stem with faint lateral stroke indication; completely clean black background.", table_cell)
        ]
    ]

    t5_3 = Table(t5_3_data, colWidths=[0.9*inch, 1.0*inch, 1.1*inch, 1.1*inch, 2.9*inch])
    t5_3.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f0f0f0')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#333333')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 2.2),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2.2),
    ]))
    story.append(t5_3)
    story.append(Paragraph("Table 5.3: Comprehensive morphological assessment of the 10 synthetic digit samples in deliverable grid.", caption_style))

    story.append(Paragraph("5.6 Discriminator Confidence Distribution at Final Epoch", sec_heading_style))
    sec5_6 = """
    Figure 5.5 illustrates the probability density distribution of Discriminator outputs at Epoch 50 across 1,000 real MNIST
    images and 1,000 synthetic digits. Real images are centered around 0.60&ndash;0.75, while generated digits are centered
    around 0.35&ndash;0.45. This healthy overlap confirms that the Discriminator has not saturated and continues to provide
    smooth gradient feedback.
    """
    story.append(Paragraph(sec5_6, body_style))

    hist_path = "results/figures/confidence_histogram.png"
    if os.path.exists(hist_path):
        hist_img = Image(hist_path, width=5.5*inch, height=1.9*inch)
        hist_img.hAlign = 'CENTER'
        story.append(hist_img)
        story.append(Paragraph("Figure 5.5: Discriminator output probability density at Epoch 50 on 1,000 real and 1,000 synthetic digits.", caption_style))

    story.append(Paragraph("5.7 Vanilla GAN vs. Conditional GAN (cGAN) Comparative Analysis", sec_heading_style))
    sec5_7 = """
    In accordance with the assignment guidelines: <i>&lsquo;This assignment is for a Vanilla GAN, not a Conditional GAN...
    the ten generated images may contain repeated digits or may not include all ten digit classes (0&ndash;9)&rsquo;</i>.
    In Vanilla GAN, generation is strictly unconditioned: the Generator maps random noise <i>z</i> to the overall data
    distribution without class guidance. Consequently, sampling 10 random vectors naturally reflects the empirical density
    of digit topologies, yielding multiple instances of high-density digits ('1's and '0's) while omitting other classes.
    By contrast, a Conditional GAN (cGAN) conditions both networks on class labels <i>y</i>, enabling targeted generation.
    """
    story.append(Paragraph(sec5_7, body_style))

    story.append(PageBreak())

    # =========================================================================
    # CHAPTER 6: CONCLUSIONS & RECOMMENDATIONS (Pages 13 & 14)
    # =========================================================================
    story.append(Paragraph("Chapter 6", chapter_num_style))
    story.append(Paragraph("Conclusions and Practical Recommendations", chapter_title_style))

    story.append(Paragraph("6.1 Summary of Experimental Findings", sec_heading_style))
    sec6_1 = """
    In this investigation for <b>Deep Learning (CS40001)</b>, an extensive theoretical and empirical study was conducted
    on a fully connected Vanilla Generative Adversarial Network for MNIST handwritten digit synthesis. Key conclusions include:
    <br/>
    1. <b>Adversarial Equilibrium:</b> Training successfully navigated the minimax landscape across 50 epochs (7,850 mini-batch updates)
       without experiencing mode collapse or discriminator saturation.
    2. <b>Three-Stage Synthesis Evolution:</b> Quantitative tracking verified a clear transition from high-entropy
       <i>Dissimilar</i> noise at Epoch 1 to structured <i>Moderate</i> proto-shapes at Epoch 25, culminating in realistic,
       <i>Similar</i> handwritten digit glyphs at Epoch 50.
    3. <b>Effective Non-Saturating Gradient:</b> Utilizing <i>L<sub>G</sub> = -log D(G(z))</i> successfully averted early
       gradient vanishing, enabling stable parameter updates throughout training.
    4. <b>Deliverables Compliance:</b> All required deliverables—including Python source code (<code>vanilla_gan_mnist.py</code>),
       the official 2&times;5 grid of 10 synthetic digits, loss plots, and this printed report—were produced.
    """
    story.append(Paragraph(sec6_1, body_style))

    story.append(Paragraph("6.2 Practical Guidelines for Vanilla GAN Stability and Design", sec_heading_style))
    sec6_2 = """
    Based on empirical observations, the following practical guidelines are recommended for training Vanilla GANs:
    <br/>
    &bull; <b>Momentum Damping in Adam (&beta;1 = 0.5):</b> In adversarial games, standard momentum (&beta;1 = 0.9) causes
    momentum accumulation that spirals outward into instability. Reducing &beta;1 to 0.5 dampens oscillatory velocity.<br/>
    &bull; <b>LeakyReLU Slope (&alpha; = 0.2):</b> Maintaining an active gradient pathway on negative activations prevents
    inactive neuron death in the Discriminator, ensuring the Generator continuously receives learning signals.<br/>
    &bull; <b>Dropout Regularization:</b> Incorporating dropout (p = 0.3) in the Discriminator softens classification boundaries,
    preventing the Discriminator from dominating and starving the Generator of informative gradients.
    """
    story.append(Paragraph(sec6_2, body_style))

    story.append(Paragraph("6.3 Future Directions and Architectural Extensions", sec_heading_style))
    sec6_3 = """
    While the fully connected Vanilla GAN demonstrated robust synthesis capabilities, promising architectural extensions include:
    <br/>
    1. <b>Deep Convolutional GANs (DCGANs):</b> Replacing dense linear layers with strided 2D convolutional and transposed
       convolutional layers to exploit spatial translation equivariance and local hierarchies.<br/>
    2. <b>Conditional GANs (cGANs):</b> Concatenating class label embeddings to the latent noise vector, enabling deterministic
       synthesis of all 10 individual digit classes on demand.<br/>
    3. <b>Wasserstein GAN with Gradient Penalty (WGAN-GP):</b> Replacing binary cross-entropy with the Earth Mover's
       distance and enforcing a 1-Lipschitz continuity constraint to provide continuous, monotonic loss metrics.
    """
    story.append(Paragraph(sec6_3, body_style))

    story.append(Paragraph("6.4 Computational Environment and Reproducibility Notes", sec_heading_style))
    sec6_4 = """
    All models were trained, evaluated, and compiled using Python 3.13.2, PyTorch 2.13.0, Torchvision 0.28.0, and ReportLab 5.1.0
    on an AMD64 architecture under Windows. Global deterministic seeding (seed = 42) was maintained throughout.
    <br/><br/>
    &bull; <b>Python Source Code:</b> <code>vanilla_gan_mnist.py</code><br/>
    &bull; <b>PDF Generation Script:</b> <code>generate_printed_project_report.py</code><br/>
    &bull; <b>Checkpoints:</b> Stored in <code>./results/checkpoints/vanilla_gan_generator.pth</code> and <code>vanilla_gan_discriminator.pth</code>.<br/>
    &bull; <b>Figures & Tables:</b> High-resolution 300 DPI exports stored in <code>./results/figures/</code> and <code>./results/training_history.csv</code>.
    """
    story.append(Paragraph(sec6_4, body_style))

    # Build document with FormalProjectReportCanvas
    doc.build(story, canvasmaker=FormalProjectReportCanvas)
    print(f"[*] Successfully compiled {output_filename}")


if __name__ == '__main__':
    build_printed_project_report("Project_Investigation_Report.pdf")
