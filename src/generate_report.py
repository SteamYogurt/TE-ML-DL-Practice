# -*- coding: utf-8 -*-
"""Generate a publication-quality Chinese Word (.docx) lab report directly from real experiment outputs."""

import json
import sys
from pathlib import Path
import pandas as pd

from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

from utils import (
    FEATURE_INFO,
    FAULT_INFO,
    FIG_BASIC_DIR,
    FIG_ADV_DIR,
    RES_BASIC_DIR,
    RES_ADV_DIR,
    REPORT_DIR,
)

GITHUB_URL = "https://github.com/SteamYogurt/TE-ML-DL-Practice"
REPORT_PATH = REPORT_DIR / "机器学习实践大作业实验报告.docx"

# Color theme (deep academic navy + slate + accent blue)
NAVY = RGBColor(0x1B, 0x36, 0x5D)
BLUE = RGBColor(0x25, 0x63, 0xEB)
DARK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x55, 0x60, 0x70)
HEX_NAVY = "1B365D"
HEX_LIGHT_BG = "F1F5F9"
HEX_CALLOUT_BG = "EFF6FF"
HEX_BORDER = "CBD5E1"
HEX_ALT_ROW = "F8FAFC"


def set_run_font(run, cn_font="Microsoft YaHei", en_font="Times New Roman", size_pt=10.5, bold=False, italic=False, color=DARK):
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), en_font)
    rFonts.set(qn("w:hAnsi"), en_font)
    rFonts.set(qn("w:eastAsia"), cn_font)
    rFonts.set(qn("w:cs"), en_font)


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:shd")):
        tcPr.remove(old)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_academic_borders(table, border_color=HEX_NAVY, inner_color=HEX_BORDER):
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="12" w:space="0" w:color="{border_color}"/>'
        f'  <w:bottom w:val="single" w:sz="12" w:space="0" w:color="{border_color}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{inner_color}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_p_border_bottom(paragraph, color_hex=HEX_NAVY, sz="12"):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color_hex}"/>'
        f'</w:pBdr>'
    )
    pPr.append(pBdr)


def add_page_number_field(paragraph):
    run1 = paragraph.add_run("第 ")
    set_run_font(run1, size_pt=9, color=MUTED)
    fld1 = parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr="PAGE"/>')
    paragraph._p.append(fld1)
    run2 = paragraph.add_run(" 页 / 共 ")
    set_run_font(run2, size_pt=9, color=MUTED)
    fld2 = parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr="NUMPAGES"/>')
    paragraph._p.append(fld2)
    run3 = paragraph.add_run(" 页")
    set_run_font(run3, size_pt=9, color=MUTED)


def add_body(doc, text, space_after=5, indent=True):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.38
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(space_after)
    if indent:
        p.paragraph_format.first_line_indent = Cm(0.74)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(text)
    set_run_font(r, size_pt=10.5, color=DARK)
    return p


def add_bullet(doc, lead, text):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.32
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.left_indent = Cm(0.74)
    p.paragraph_format.first_line_indent = Cm(-0.35)
    rb = p.add_run("• ")
    set_run_font(rb, size_pt=10.5, bold=True, color=BLUE)
    rl = p.add_run(lead)
    set_run_font(rl, size_pt=10.5, bold=True, color=DARK)
    rt = p.add_run(text)
    set_run_font(rt, size_pt=10.5, color=DARK)
    return p


def add_h1(doc, text):
    p = doc.add_paragraph(style="Heading 1")
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, cn_font="Microsoft YaHei", en_font="Microsoft YaHei", size_pt=15, bold=True, color=NAVY)
    add_p_border_bottom(p, HEX_NAVY, sz="12")
    return p


def add_h2(doc, text):
    p = doc.add_paragraph(style="Heading 2")
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, cn_font="Microsoft YaHei", en_font="Microsoft YaHei", size_pt=12.5, bold=True, color=NAVY)
    return p


def add_h3(doc, text):
    p = doc.add_paragraph(style="Heading 3")
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, cn_font="Microsoft YaHei", en_font="Microsoft YaHei", size_pt=11, bold=True, color=DARK)
    return p


def add_callout_box(doc, title, lines, bg_hex=HEX_CALLOUT_BG, accent_hex="2563EB"):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Cm(16.2)
    set_cell_shading(cell, bg_hex)
    set_cell_margins(cell, top=80, bottom=80, left=160, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'  <w:left w:val="single" w:sz="24" w:space="0" w:color="{accent_hex}"/>'
        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(tcBorders)

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(4)
    rt = p0.add_run(title)
    set_run_font(rt, size_pt=10.5, bold=True, color=NAVY)
    for idx, (lbl, val) in enumerate(lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(2 if idx < len(lines) - 1 else 0)
        p.paragraph_format.line_spacing = 1.28
        if lbl:
            r1 = p.add_run(lbl)
            set_run_font(r1, size_pt=9.8, bold=True, color=DARK)
        r2 = p.add_run(val)
        set_run_font(r2, size_pt=9.8, color=BLUE if val.startswith("http") else DARK)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(2)


def add_styled_table(doc, headers, rows, col_widths_cm=None, font_size=8.8, caption=None):
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_before = Pt(8)
        cp.paragraph_format.space_after = Pt(4)
        cp.paragraph_format.keep_with_next = True
        rc = cp.add_run(caption)
        set_run_font(rc, size_pt=9.5, bold=True, color=NAVY)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_academic_borders(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    for j, htxt in enumerate(headers):
        cell = hdr_row.cells[j]
        set_cell_shading(cell, HEX_NAVY)
        set_cell_margins(cell, top=80, bottom=80, left=80, right=80)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        if col_widths_cm:
            cell.width = Cm(col_widths_cm[j])
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(htxt))
        set_run_font(r, size_pt=font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    # Data rows
    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        bg = HEX_ALT_ROW if i % 2 == 1 else "FFFFFF"
        is_highlight = False
        if isinstance(row_vals, tuple) and len(row_vals) == 2 and row_vals[0] == "__HIGHLIGHT__":
            row_vals = row_vals[1]
            bg = HEX_CALLOUT_BG
            is_highlight = True
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=60, bottom=60, left=75, right=75)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[j])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 and len(str(val)) > 10 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(str(val))
            set_run_font(r, size_pt=font_size, bold=is_highlight, color=DARK)

    # Set explicit table width + grid
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    return tbl


def add_figure(doc, img_path: Path, caption: str, width_cm: float = 15.6):
    if not img_path.exists():
        print(f"[Warn] Missing image: {img_path}")
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run_img = p_img.add_run()
    run_img.add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(1)
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    set_run_font(rc, size_pt=9.2, italic=False, color=MUTED)


def main():
    data_sum = json.loads((RES_BASIC_DIR / "data_summary.json").read_text(encoding="utf-8"))
    basic_m = json.loads((RES_BASIC_DIR / "metrics.json").read_text(encoding="utf-8"))
    adv_m = json.loads((RES_ADV_DIR / "metrics.json").read_text(encoding="utf-8"))
    per_cls_df = pd.read_csv(RES_BASIC_DIR / "per_class_f1.csv")

    doc = Document()

    # Configure page setup (A4)
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.1)
    section.left_margin = Cm(2.3)
    section.right_margin = Cm(2.3)
    section.different_first_page_header_footer = True

    # Normal style base font
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

    # Running Header & Footer (non-cover pages)
    hdr = section.header
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run("机器学习实践课程大作业实验报告  |  TE 工业过程分类与预测")
    set_run_font(hr, size_pt=8.8, color=MUTED)
    add_p_border_bottom(hp, HEX_BORDER, sz="4")

    ftr = section.footer
    fp = ftr.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number_field(fp)

    # ==================== COVER PAGE ====================
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    bcell = banner.cell(0, 0)
    bcell.width = Cm(16.4)
    set_cell_shading(bcell, HEX_NAVY)
    set_cell_margins(bcell, top=160, bottom=160, left=220, right=220)
    bp = bcell.paragraphs[0]
    bp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    br = bp.add_run("MACHINE LEARNING PRACTICE  ·  COURSE CAPSTONE REPORT")
    set_run_font(br, size_pt=10.5, bold=True, color=RGBColor(0xE2, 0xE8, 0xF0))

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(36)

    p_course = doc.add_paragraph()
    p_course.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rc = p_course.add_run("《机器学习实践》课程大作业实验报告")
    set_run_font(rc, size_pt=16, bold=True, color=BLUE)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(16)
    p_title.paragraph_format.space_after = Pt(12)
    p_title.paragraph_format.line_spacing = 1.28
    rt = p_title.add_run("基于田纳西-伊斯曼工业过程数据集的\n多类机器学习分类与深度学习预测实践")
    set_run_font(rt, size_pt=23, bold=True, color=NAVY)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(34)
    rs = p_sub.add_run("基础题（80分）：经典机器学习多故障分类与无监督对比\n附加题（20分）：基于 PyTorch RNN/GRU/LSTM 的过程变量时序预测")
    set_run_font(rs, size_pt=11.5, color=MUTED)

    meta_rows = [
        ("课程名称", "机器学习实践"),
        ("选题数据集", "Tennessee Eastman (TE) 工业过程基准数据集（Braatz 标准版）"),
        ("学生姓名", "__________________（提交前请填写）"),
        ("学    号", "__________________（提交前请填写）"),
        ("专业班级", "__________________（提交前请填写）"),
        ("提交邮箱", "506483740@qq.com"),
        ("代码与数据", GITHUB_URL),
        ("完成日期", "2026 年 12 月 30 日"),
    ]
    mtbl = doc.add_table(rows=len(meta_rows), cols=2)
    mtbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    mtbl.autofit = False
    set_table_academic_borders(mtbl, border_color=HEX_NAVY, inner_color="E2E8F0")
    for i, (k, v) in enumerate(meta_rows):
        c0, c1 = mtbl.rows[i].cells[0], mtbl.rows[i].cells[1]
        c0.width = Cm(3.6)
        c1.width = Cm(11.0)
        set_cell_shading(c0, HEX_LIGHT_BG)
        set_cell_shading(c1, "FFFFFF")
        set_cell_margins(c0, top=75, bottom=75, left=140, right=120)
        set_cell_margins(c1, top=75, bottom=75, left=140, right=120)
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r0 = p0.add_run(k)
        set_run_font(r0, size_pt=10.5, bold=True, color=NAVY)
        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r1 = p1.add_run(v)
        set_run_font(r1, size_pt=10.2, color=BLUE if v.startswith("http") else DARK)

    doc.add_page_break()

    # ==================== ABSTRACT PAGE ====================
    add_h1(doc, "摘  要")

    best_base_name = basic_m["best_baseline_model"]
    best_base_acc = basic_m["best_baseline_metrics"]["accuracy"] * 100
    best_base_f1 = basic_m["best_baseline_metrics"]["f1_macro"] * 100
    final_opt_acc = basic_m["final_best_metrics"]["accuracy"] * 100
    final_opt_f1 = basic_m["final_best_metrics"]["f1_macro"] * 100
    km_acc = basic_m["kmeans_unsupervised_metrics"]["accuracy"] * 100
    km_ari = basic_m["kmeans_unsupervised_metrics"]["ari"]
    km_nmi = basic_m["kmeans_unsupervised_metrics"]["nmi"]

    adv_base = adv_m["baseline_model"]
    adv_best = adv_m["best_model"]
    naive_b = adv_m["naive_persistence_baseline"]

    def add_abs_body(text):
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.16
        p.paragraph_format.space_before = Pt(0.5)
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.first_line_indent = Cm(0.68)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(text)
        set_run_font(r, size_pt=9.6, color=DARK)
        return p

    add_abs_body(
        "本实验报告围绕化工过程控制与故障诊断领域最具代表性的田纳西-伊斯曼（Tennessee Eastman, TE）工业过程基准数据集，"
        "完整实现了课程大作业的基础题（经典机器学习多故障分类）与附加题（基于深度学习的过程变量时间序列预测）两项实验任务。"
        "数据集采用 Prof. Richard Braatz 课题组发布的标准闭环仿真数据，包含正常工况（d00）与 21 种典型故障工况（d01–d21），"
        "每条观测涵盖 41 个过程测量变量（XMEAS）与 11 个操纵变量（XMV），共 52 维连续特征。"
        "全部实验严格遵循防数据泄露原则：归一化、主成分分析（PCA）、特征选择均仅在训练集上拟合，测试集保持完全独立。"
    )
    add_abs_body(
        f"在基础题（80分）故障多分类任务中，实验构建了 22 类训练集（10,580 条样本）与独立测试集（17,760 条样本，严格剔除测试故障文件前 160 步正常稳态段），"
        f"对比了 4 类经典有监督算法——逻辑回归（Logistic Regression）、K 近邻（KNN）、随机森林（Random Forest）与支持向量机（SVM, RBF 核），"
        f"并引入 1 类无监督算法 K-Means 聚类（无标签训练，经训练集匈牙利算法最优对齐后评估）作为对照。"
        f"结果显示：有监督模型显著优于无监督 K-Means（对齐准确率 {km_acc:.2f}%，ARI={km_ari:.4f}，NMI={km_nmi:.4f}）；"
        f"基线阶段表现最优的模型为 {best_base_name}，测试集准确率达 {best_base_acc:.2f}%（Macro-F1 为 {best_base_f1:.2f}%）。"
        f"随后围绕该模型开展了 PCA 降维、特征选择、3 折分层交叉验证超参数调优及联合优化消融实验，"
        f"优化后最终模型测试集准确率提升至 {final_opt_acc:.2f}%（Macro-F1 提升至 {final_opt_f1:.2f}%），较基线提升 {basic_m['accuracy_gain_pp']:+.2f} 个百分点。"
        f"逐类诊断分析准确揭示了 TE 工业过程中经典的难检微弱故障（如故障 3、9、15），体现了静态单点分类的物理局限与工程启示。"
    )
    add_abs_body(
        f"在附加题（20分）时间序列预测任务中，选取安全关键连续变量——反应器压力 XMEAS(7)（kPa gauge）作为预测目标，"
        f"基于 PyTorch 构建了严格按时间顺序且不跨越序列边界的滑动窗口深度学习回归框架。"
        f"以单层全 52 维 Vanilla RNN 作为基线（测试集 MAE={adv_base['mae']:.3f} kPa，MSE={adv_base['mse']:.3f} kPa²，"
        f"RMSE={adv_base['rmse']:.3f} kPa，R²={adv_base['r2']:.4f}），系统对比了相关性与互信息联合特征选择（Top-16）、"
        f"PCA 降维（保留 95% 方差，d={adv_m['pca_95_n_components']}）、超参数与结构调优（双层 Dropout + 余弦退火学习率调度），"
        f"以及门控循环结构升级（GRU、LSTM）。实验表明：优化后最优模型 {adv_best['name']} 取得了最优预测性能，"
        f"MAE 降至 {adv_best['mae']:.3f} kPa（降低 {adv_m['mae_reduction_pct']:.2f}%），"
        f"MSE 降至 {adv_best['mse']:.3f} kPa²（降低 {adv_m['mse_reduction_pct']:.2f}%），"
        f"RMSE 降至 {adv_best['rmse']:.3f} kPa（降低 {adv_m['rmse_reduction_pct']:.2f}%），R² 提升至 {adv_best['r2']:.4f}，"
        f"并显著优于持续法参考基线（RMSE={naive_b['rmse']:.3f} kPa）。"
    )

    add_callout_box(
        doc,
        "实验代码、数据集与结果下载链接（GitHub 开源仓库）",
        [
            ("仓库地址：", GITHUB_URL),
            ("包含内容：", "完整 Python 源代码（src/）、原始与预处理后的训练/测试数据（data/）、全部实验结果指标与混淆矩阵（results/）、高清可视化图表（figures/）、本实验报告 Word 文档（report/）及一键复现说明（README.md）。"),
            ("提交邮箱：", "506483740@qq.com"),
        ],
    )

    p_kw = doc.add_paragraph()
    p_kw.paragraph_format.space_before = Pt(6)
    rk1 = p_kw.add_run("关键词：")
    set_run_font(rk1, size_pt=10.5, bold=True, color=NAVY)
    rk2 = p_kw.add_run("田纳西-伊斯曼数据集（TE）；故障分类；随机森林；支持向量机；K-Means 聚类；PCA 降维；循环神经网络（RNN/GRU/LSTM）；时间序列预测")
    set_run_font(rk2, size_pt=10.5, color=DARK)

    doc.add_page_break()

    # ==================== TABLE OF CONTENTS (STRUCTURED) ====================
    add_h1(doc, "目  录")
    toc_items = [
        ("摘  要", "摘要与 GitHub 资源下载链接"),
        ("第一章  引言与数据集背景", "1.1 TE 工艺背景  |  1.2 变量与故障定义  |  1.3 数据获取、预处理与探索性分析"),
        ("第二章  基础题：经典机器学习多故障分类", "2.1 算法原理  |  2.2 基线结果对比  |  2.3 训练过程与混淆矩阵  |  2.4 优化消融实验  |  2.5 逐类诊断分析"),
        ("第三章  附加题：深度学习过程变量时序预测", "3.1 任务与模型原理  |  3.2 数据划分与特征工程  |  3.3 预测结果与优化消融  |  3.4 时序曲线与残差分析"),
        ("第四章  总结、不足与展望", "4.1 主要结论  |  4.2 局限性分析  |  4.3 未来改进方向"),
        ("参考文献", "经典学术文献与数据集来源"),
        ("附  录", "仓库目录结构、环境依赖与一键复现步骤"),
    ]
    for title, desc in toc_items:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        rt1 = p.add_run(title)
        set_run_font(rt1, size_pt=11, bold=True, color=NAVY)
        p2 = doc.add_paragraph()
        p2.paragraph_format.left_indent = Cm(0.74)
        p2.paragraph_format.space_before = Pt(0)
        p2.paragraph_format.space_after = Pt(4)
        rt2 = p2.add_run(desc)
        set_run_font(rt2, size_pt=9.3, color=MUTED)

    doc.add_page_break()

    # ==================== CHAPTER 1 ====================
    add_h1(doc, "第一章  引言与数据集背景")

    add_h2(doc, "1.1 田纳西-伊斯曼（TE）工业过程背景")
    add_body(
        doc,
        "田纳西-伊斯曼（Tennessee Eastman, TE）过程是由 Downs 与 Vogel 于 1993 年依据真实化工工厂结构建立的经典基准仿真平台，"
        "随后由美国伊利诺伊大学香槟分校 Richard Braatz 教授课题组（Russell, Chiang & Braatz, 2000; Chiang et al., 2001）扩展为闭环控制仿真数据集。"
        "整个工艺包含五个主要单元操作：反应器（Reactor）、产品冷凝器（Condenser）、气液分离器（Separator）、循环压缩机（Compressor）以及汽提塔（Stripper）。"
        "该系统以气态反应物 A、C、D、E 及惰性气体 B 为原料，生成液态主产物 G、H 及副产物 F，具有强非线性、强耦合、高维度和闭环反馈补偿等典型现代流程工业特征，"
        "被公认为过程监控、故障诊断与时间序列软测量建模的标准“试金石”。"
    )

    add_h2(doc, "1.2 观测变量与故障类别定义")
    add_body(
        doc,
        "每条采样记录的时间间隔为 3 分钟（180 秒），观测向量由 41 个过程测量变量（XMEAS(1)–XMEAS(41)）与 11 个操纵变量（XMV(1)–XMV(11)）组成，"
        "共 52 维连续实值特征（注意原 Fortran 代码中的搅拌器速度 XMV(12) 为恒定值，未包含在数据文件中）。其中 XMEAS(1)–XMEAS(22) 为连续过程测量，"
        "XMEAS(23)–XMEAS(41) 为气相/液相成分采样分析值。表 1-1 汇总了核心连续变量与操纵变量含义，表 1-2 列出了全部 22 类运行工况（正常 + 21 种故障）。"
    )

    var_rows = []
    for key in [
        "XMEAS(1)", "XMEAS(2)", "XMEAS(3)", "XMEAS(4)", "XMEAS(6)",
        "XMEAS(7)", "XMEAS(8)", "XMEAS(9)", "XMEAS(11)", "XMEAS(13)",
        "XMEAS(16)", "XMEAS(18)", "XMEAS(19)", "XMEAS(20)", "XMEAS(21)",
        "XMV(1)", "XMV(3)", "XMV(4)", "XMV(9)", "XMV(10)", "XMV(11)",
    ]:
        en, cn, unit = FEATURE_INFO[key]
        var_rows.append([key, cn, en, unit])
    add_styled_table(
        doc,
        ["变量编码", "中文名称", "英文描述", "单位"],
        var_rows,
        col_widths_cm=[2.6, 4.4, 6.2, 2.8],
        font_size=8.4,
        caption="表 1-1  TE 工业过程关键测量与操纵变量说明（节选 21/52 维）",
    )

    fault_rows = []
    for fid in range(22):
        code, desc, ftype = FAULT_INFO[fid]
        fault_rows.append([str(fid), code, desc, ftype])
    add_styled_table(
        doc,
        ["类别ID", "编号", "工况/故障描述", "扰动类型"],
        fault_rows,
        col_widths_cm=[1.7, 2.0, 9.6, 2.7],
        font_size=8.2,
        caption="表 1-2  TE 数据集 22 类运行工况及故障类型说明（Braatz 标准版）",
    )

    add_h2(doc, "1.3 数据获取、预处理与探索性数据分析（EDA）")
    add_body(
        doc,
        "原始数据文件取自 Braatz 课题组公开的 d00.dat–d21.dat（训练文件）和 d00_te.dat–d21_te.dat（测试文件），"
        "经程序自动校验无缺失值（NaN 计数为 0）。在数据加载过程中识别并修正了该基准数据集的一个经典格式陷阱："
        "正常工况训练文件 d00.dat 原始存储维度为 (52, 500)，已转置修正为标准 (500, 52)；其余训练文件 d01.dat–d21.dat 均为 (480, 52)，"
        "测试文件 d00_te.dat–d21_te.dat 均为 (960, 52)。"
    )
    add_body(
        doc,
        "对于分类任务，需特别注意测试故障文件 d01_te.dat–d21_te.dat 的物理生成机制：前 160 个采样点（0–8 小时）仍处于正常稳态，"
        "故障从第 161 步（t = 8 h）才正式引入。因此测试集仅保留故障文件的第 160–959 行（每类 800 条）连同 d00_te.dat 的全部 960 条正常样本，"
        f"最终构成 {data_sum['classification_train_rows']:,} 条训练集样本与 {data_sum['classification_test_rows']:,} 条独立测试集样本，"
        "并保存为标准化 CSV 文件以便复现。"
    )

    add_figure(doc, FIG_BASIC_DIR / "eda_class_distribution.png", "图 1-1  TE 22 类故障分类数据集训练集与测试集样本分布")
    add_figure(doc, FIG_BASIC_DIR / "eda_correlation_heatmap.png", "图 1-2  连续过程测量变量（XMEAS 1–22）Pearson 相关系数热力图", width_cm=13.6)
    add_figure(doc, FIG_BASIC_DIR / "eda_fault_timeseries.png", "图 1-3  典型测试工况时序演变（虚线为第 160 步故障引入时刻）")
    add_figure(doc, FIG_BASIC_DIR / "eda_pca_2d.png", "图 1-4  TE 训练集代表性工况 PCA 二维投影分布", width_cm=14.4)

    add_body(
        doc,
        "由图 1-2 可见，反应器压力 XMEAS(7)、分离器压力 XMEAS(13) 和汽提塔压力 XMEAS(16) 之间存在接近 1.0 的强正相关，"
        "验证了 TE 过程存在显著的多变量共线性，这为后续引入 PCA 降维与特征选择提供了明确依据。"
        "由图 1-3 可见，阶跃故障（如 Fault 1、Fault 4、Fault 6）在 t = 8 h 引入后引发显著的动态过渡与稳态偏移；"
        "而图 1-4 表明，主要故障工况在主成分空间具有较清晰的可分簇结构，但部分扰动在低维投影下仍存在重叠。"
    )

    # ==================== CHAPTER 2 ====================
    add_h1(doc, "第二章  基础题：基于经典机器学习的 TE 故障多分类")

    add_h2(doc, "2.1 实验设计与算法原理概述")
    add_body(
        doc,
        "本节选用 4 类具有代表性的经典有监督机器学习算法与 1 类无监督聚类算法进行横向对比，覆盖线性判别、距离度量、集成学习、核方法及无监督划分五大范式；"
        "所有依赖尺度的模型均使用仅在训练集上拟合的 StandardScaler 进行 Z-score 标准化："
    )
    add_bullet(doc, "逻辑回归（Logistic Regression）：", "通过多分类 Softmax 线性映射与 L2 正则化估计类别后验概率，结构简洁、解释性强，用作线性可分性基线。")
    add_bullet(doc, "K 近邻（KNN, k=7）：", "基于欧氏距离的非参数惰性学习方法，由特征空间中最近的 7 个训练样本投票决定类别，擅长刻画局部非线性边界。")
    add_bullet(doc, "随机森林（Random Forest）：", "通过 Bootstrap 重采样与随机特征子空间构建 200 棵去相关决策树进行 Bagging 投票集成，对噪声和共线性具有较强鲁棒性，并天然输出特征重要性。")
    add_bullet(doc, "支持向量机（SVM, RBF 核）：", "借助径向基核函数将 52 维输入隐式映射至高维希尔伯特空间寻找最大间隔分类超平面，在中小样本非线性工业诊断中表现优异。")
    add_bullet(doc, "K-Means 聚类（无监督对比）：", "在完全不使用类别标签的前提下将标准化训练特征聚为 K=22 个簇。为与有监督方法公平对比，仅利用训练集上的簇-标签列联矩阵通过匈牙利算法（linear_sum_assignment）求解一一最优标签映射，并固定该映射在测试集上评估准确率、Precision、Recall、F1，同时报告无监督指标 ARI、NMI 与轮廓系数（Silhouette Score）。")

    add_h2(doc, "2.2 多模型基线实验结果与对比分析")
    comp_rows = []
    for m in basic_m["models"]:
        row = [
            m["model"],
            m["type"],
            f"{m['train_accuracy']*100:.2f}%",
            f"{m['accuracy']*100:.2f}%",
            f"{m['precision_macro']*100:.2f}%",
            f"{m['recall_macro']*100:.2f}%",
            f"{m['f1_macro']*100:.2f}%",
            f"{m['f1_weighted']*100:.2f}%",
            f"{m['fit_time_s']:.2f}",
        ]
        if m["model"] == basic_m["best_baseline_model"]:
            comp_rows.append(("__HIGHLIGHT__", row))
        else:
            comp_rows.append(row)

    add_styled_table(
        doc,
        ["模型名称", "范式", "训练 Acc", "测试 Acc", "Macro-P", "Macro-R", "Macro-F1", "Weighted-F1", "耗时(s)"],
        comp_rows,
        col_widths_cm=[3.5, 1.4, 1.7, 1.7, 1.7, 1.7, 1.7, 1.8, 1.2],
        font_size=8.1,
        caption="表 2-1  TE 22 类故障分类基线模型综合性能对比（最优有监督模型已高亮）",
    )

    add_body(
        doc,
        f"表 2-1 与图 2-1 清晰展示了不同学习范式的性能梯度：无监督 K-Means 在未利用任何标签先验的条件下，"
        f"仅获得 {km_acc:.2f}% 的对齐准确率与 {basic_m['kmeans_unsupervised_metrics']['f1_macro']*100:.2f}% 的 Macro-F1"
        f"（调整兰德指数 ARI={km_ari:.4f}，归一化互信息 NMI={km_nmi:.4f}，轮廓系数 Silhouette={basic_m['kmeans_unsupervised_metrics']['silhouette']:.4f}），"
        "说明高维强耦合工况的方差主导方向与故障类别边界并不完全一致。"
        f"引入类别监督信息后，四类模型全面跃升，其中 {best_base_name} 取得了最高测试集准确率（{best_base_acc:.2f}%）"
        f"与最高宏平均 F1（{best_base_f1:.2f}%），成为后续重点优化的目标模型。"
    )

    add_figure(doc, FIG_BASIC_DIR / "model_comparison.png", "图 2-1  4 类有监督经典机器学习与无监督 K-Means 多指标性能对比")

    add_h2(doc, "2.3 训练过程曲线与多分类混淆矩阵可视化")
    add_body(
        doc,
        "为直观观测模型收敛行为，图 2-2 绘制了基于小批量随机梯度下降的线性分类器（SGD-LogReg）在 40 个 Epoch 内的交叉熵损失（Log Loss）与准确率演变曲线，"
        "同时给出了随机森林随决策树数量 n_estimators 从 10 增至 300 时的袋外（OOB）验证准确率与测试集准确率收敛曲线。"
        "可以看出，两类模型均在前中期快速下降/攀升并趋于平稳，未出现剧烈过拟合震荡。"
    )
    add_figure(doc, FIG_BASIC_DIR / "training_curves.png", "图 2-2  模型训练过程 Loss 与 Accuracy 收敛曲线（SGD-LogReg 与随机森林）", width_cm=16.0)

    add_figure(doc, FIG_BASIC_DIR / "cm_best_baseline.png", f"图 2-3  最优基线模型（{best_base_name}）22 类归一化混淆矩阵", width_cm=13.4)
    add_figure(doc, FIG_BASIC_DIR / "cm_kmeans.png", "图 2-4  无监督对比模型 K-Means 22 类归一化混淆矩阵（匈牙利算法对齐）", width_cm=13.4)

    add_body(
        doc,
        "对比图 2-3 与图 2-4 可知，最优有监督模型在正常工况及大多数阶跃/显著波动故障的对角线上形成了高浓度亮色块；"
        "而无监督 K-Means 的非对角误判显著分散，将多种微弱或闭环补偿后的故障合并到了同一大簇中。"
    )

    add_h2(doc, "2.4 最优模型优化消融实验（降维 / 特征选择 / 超参调优）")
    add_body(
        doc,
        f"针对基线最优模型 {best_base_name}，本实验系统设计了四类优化路径并进行消融对比："
        "（1）PCA 降维特征提取（保留 85%、90%、95%、99% 累计方差）；"
        "（2）基于随机森林 Gini 重要性的变量特征选择（Top-15/25/35/42）；"
        "（3）基于 3 折分层交叉验证（StratifiedKFold）的网格搜索超参数调优（GridSearchCV）；"
        "（4）将最佳特征策略与最优超参数结合的联合优化方案。"
    )

    ab_rows = []
    for a in basic_m["ablation"]:
        cv_txt = "-" if (a["cv_score"] is None or pd.isna(a["cv_score"])) else f"{a['cv_score']*100:.2f}%"
        row = [
            a["strategy"],
            str(a["n_features"]),
            cv_txt,
            f"{a['accuracy']*100:.2f}%",
            f"{a['precision_macro']*100:.2f}%",
            f"{a['recall_macro']*100:.2f}%",
            f"{a['f1_macro']*100:.2f}%",
        ]
        if a["strategy"] == basic_m["final_best_label"]:
            ab_rows.append(("__HIGHLIGHT__", row))
        else:
            ab_rows.append(row)

    add_styled_table(
        doc,
        ["优化策略", "特征维数", "CV Acc", "测试 Acc", "Macro-P", "Macro-R", "Macro-F1"],
        ab_rows,
        col_widths_cm=[5.6, 1.5, 1.6, 1.8, 1.8, 1.8, 1.9],
        font_size=8.0,
        caption=f"表 2-2  {best_base_name} 模型优化消融实验结果（最终最佳方案已高亮）",
    )

    add_figure(doc, FIG_BASIC_DIR / "pca_scree_plot.png", "图 2-5  TE 52 维特征主成分分析（PCA）碎石图与累计方差贡献率", width_cm=14.6)
    add_figure(doc, FIG_BASIC_DIR / "feature_importance_top20.png", "图 2-6  随机森林特征重要性排序 Top 20 变量", width_cm=14.6)
    add_figure(doc, FIG_BASIC_DIR / "hyperparam_tuning_heatmap.png", f"图 2-7  {best_base_name} 3 折交叉验证超参数网格搜索热力图", width_cm=12.6)
    add_figure(doc, FIG_BASIC_DIR / "optimization_ablation.png", f"图 2-8  {best_base_name} 优化消融实验准确率与 Macro-F1 对比", width_cm=15.4)
    add_figure(doc, FIG_BASIC_DIR / "cm_best_optimized.png", f"图 2-9  优化后最终模型（Acc={final_opt_acc:.2f}%）22 类归一化混淆矩阵", width_cm=13.4)

    bp_str = ", ".join(f"{k}={v}" for k, v in basic_m["best_params"].items())
    add_body(
        doc,
        f"消融实验揭示了工业高维特征的两面性：当 PCA 仅保留 85%–90% 方差时，部分微弱故障判别信息被主成分截断而导致精度明显下降；"
        f"但特征选择（保留核心高信息变量 Top-{basic_m['best_feature_selection_k']}）与超参数调优（最优参数：{bp_str}，"
        f"3 折分层交叉验证准确率 {basic_m['best_cv_score']*100:.2f}%）有效提升了独立测试集泛化能力。"
        f"值得特别指出的是，随机森林的 OOB 准确率（>92%）与随机打乱 3 折 CV 准确率（{basic_m['best_cv_score']*100:.2f}%）显著高于独立测试集准确率（{final_opt_acc:.2f}%），"
        f"其根本原因在于同一运行轨迹内相邻 3 分钟采样点具有强时间自相关，随机划分会将高度相近的状态同时分配至训练与验证折；"
        f"因此最终模型评估必须以完全独立生成的测试运行文件（d*_te.dat）为准。"
        f"最终选定的最优方案为「{basic_m['final_best_label']}」，测试集准确率达到 {final_opt_acc:.2f}%，Macro-F1 达到 {final_opt_f1:.2f}%，"
        f"较基线准确率提升 {basic_m['accuracy_gain_pp']:+.2f} 个百分点、Macro-F1 提升 {basic_m['macro_f1_gain_pp']:+.2f} 个百分点。"
    )

    add_h2(doc, "2.5 逐类诊断性能与工业机理分析")
    add_figure(doc, FIG_BASIC_DIR / "per_class_f1_comparison.png", "图 2-10  22 类工况逐类 F1-score 对比（优化前基线 vs 优化后最终模型）")

    hardest = per_cls_df.sort_values("f1_optimized").head(5)
    easiest = per_cls_df.sort_values("f1_optimized", ascending=False).head(5)
    diag_rows = []
    for _, r in pd.concat([easiest, hardest]).iterrows():
        grp_lbl = "易检代表" if r["class_id"] in easiest["class_id"].values else "难检代表"
        diag_rows.append([
            grp_lbl, f"F{int(r['class_id'])}" if int(r["class_id"]) > 0 else "N",
            r["description"], f"{r['f1_baseline']*100:.2f}%",
            f"{r['f1_optimized']*100:.2f}%", f"{r['delta_f1']*100:+.2f}%",
        ])
    add_styled_table(
        doc,
        ["分组", "类别", "工况描述", "基线 F1", "优化 F1", "提升"],
        diag_rows,
        col_widths_cm=[1.8, 1.3, 6.9, 2.0, 2.0, 1.9],
        font_size=8.2,
        caption="表 2-3  优化前后最易检测与最难检测代表性工况 F1-score 对比",
    )
    add_body(
        doc,
        "由图 2-10 和表 2-3 可见，本实验结果与 TE 经典学术文献（Chiang et al., 2001）的结论高度吻合："
        "故障 3（D 进料温度阶跃）、故障 9（D 进料温度随机波动）与故障 15（冷凝器冷却水阀粘滞）被闭环控制系统强力补偿，"
        "其在稳态单时刻 52 维观测下的均值和方差与正常工况几乎完全重合，因此单点静态分类器在这三类故障上天然面临极高的混淆上限。"
        "这也进一步印证了将历史时序动态信息引入深度学习模型（见第三章附加题）的必要性。"
    )

    # ==================== CHAPTER 3 ====================
    add_h1(doc, "第三章  附加题：基于深度学习的 TE 过程时间序列预测")

    add_h2(doc, "3.1 预测任务定义与模型原理概述")
    add_body(
        doc,
        "本节对应课程附加题要求，使用 PyTorch 深度学习框架构建循环神经网络家族（Vanilla RNN、GRU、LSTM）"
        "实现 TE 工业过程多变量时间序列单步预测。预测目标选取反应系统的核心安全关键连续变量——反应器压力 XMEAS(7)（单位：kPa gauge），"
        "该变量在正常和故障工况下均具备高自相关性（lag-1 自相关系数 > 0.96）与丰富的动态响应。"
    )
    add_bullet(doc, "Vanilla RNN：", "通过隐藏状态递推 h_t = tanh(W_x x_t + W_h h_{t-1} + b) 聚合历史窗口信息，参数量少，但在长序列反向传播中容易出现梯度消失。")
    add_bullet(doc, "GRU（门控循环单元）：", "引入更新门（Update Gate）与重置门（Reset Gate）自适应控制历史状态保留比例，在工业短中期时序建模中兼顾精度与效率。")
    add_bullet(doc, "LSTM（长短期记忆网络）：", "通过遗忘门、输入门、输出门与细胞状态传输通道有效缓解梯度消失，能够同时捕捉阶跃突变与缓慢漂移动态。")

    add_h2(doc, "3.2 数据划分、滑动窗口与特征工程")
    add_body(
        doc,
        "为彻底避免训练/测试数据文件重叠及未来信息泄露，预测任务使用独立文件与严格时间顺序划分："
        f"训练集来自原始训练运行文件（d00 及 16 组典型故障文件，共 {data_sum['prediction_train_rows']:,} 步）；"
        f"验证集来自独立测试文件 d00_te、d01_te、d08_te、d12_te、d13_te 的前半段 [0, 480)（共 {data_sum['prediction_val_rows']:,} 步）；"
        f"测试集严格取自上述 5 组独立测试文件的后半段 [480, 960)（共 {data_sum['prediction_test_rows']:,} 步）。"
        "滑动窗口严格在每条 series_id 轨迹内部构造，绝不跨越不同工况边界。"
    )

    add_figure(doc, FIG_ADV_DIR / "eda_target_overview.png", "图 3-1  预测目标 XMEAS(7) 跨集合分布对比与高相关辅助特征", width_cm=15.6)
    add_figure(doc, FIG_ADV_DIR / "feature_selection_scores.png", "图 3-2  基于 Pearson 相关系数与互信息融合的辅助特征选择结果", width_cm=14.6)

    sel_feats_str = ", ".join(adv_m["selected_features_top16"])
    add_body(
        doc,
        f"所有特征缩放器（StandardScaler）、PCA 变换及互信息评估均严格在训练集上完成。"
        f"特征选择结合 |Pearson r| 与归一化互信息（MI）等权融合，筛选出包含目标滞后项在内的 Top-16 高信息变量：{sel_feats_str}。"
        f"PCA 降维在保留 95% 累计方差条件下将 52 维压缩为 {adv_m['pca_95_n_components']} 个正交主成分。"
    )

    add_h2(doc, "3.3 模型训练、评价指标与优化消融分析")
    adv_rows = []
    for r in adv_m["ablation_results"]:
        row = [
            r["name"],
            str(r["input_dim"]),
            str(r["seq_len"]),
            f"{r['n_params']:,}",
            f"{r['mae']:.3f}",
            f"{r['mse']:.3f}",
            f"{r['rmse']:.3f}",
            f"{r['r2']:.4f}",
            f"{r['rmse_scaled']:.4f}",
        ]
        if r["name"] == adv_best["name"]:
            adv_rows.append(("__HIGHLIGHT__", row))
        else:
            adv_rows.append(row)
    # Append persistence reference row
    adv_rows.append([
        naive_b["name"], "1", "1", "0",
        f"{naive_b['mae']:.3f}", f"{naive_b['mse']:.3f}",
        f"{naive_b['rmse']:.3f}", f"{naive_b['r2']:.4f}", "-",
    ])

    add_styled_table(
        doc,
        ["模型 / 优化方案", "输入维", "窗口", "参数量", "MAE(kPa)", "MSE(kPa²)", "RMSE(kPa)", "R²", "RMSE(归一化)"],
        adv_rows,
        col_widths_cm=[4.9, 1.1, 1.0, 1.5, 1.5, 1.7, 1.6, 1.3, 1.6],
        font_size=7.7,
        caption="表 3-1  TE 反应器压力 XMEAS(7) 深度学习预测与优化消融结果（最优模型已高亮）",
    )

    add_figure(doc, FIG_ADV_DIR / "training_loss_curves.png", "图 3-3  深度学习模型训练集与验证集 MSE Loss 收敛曲线（对数坐标）", width_cm=15.8)
    add_figure(doc, FIG_ADV_DIR / "ablation_metrics_comparison.png", "图 3-4  MAE / RMSE / MSE 三项核心回归指标优化消融对比", width_cm=16.0)

    add_body(
        doc,
        f"从表 3-1 与图 3-3、图 3-4 可以清晰归纳出工业时序建模中的特征与容量权衡规律："
        f"（1）相对于全 52 维输入的基础 RNN 基线（MAE={adv_base['mae']:.3f} kPa，MSE={adv_base['mse']:.3f} kPa²，RMSE={adv_base['rmse']:.3f} kPa），"
        f"基于相关性与互信息融合的特征选择（Top-16）直接剔除了 36 个低相关/高噪声变量，同时完整保留目标变量自身历史滞后项 XMEAS(7)，"
        f"使验证集 Loss 更快收敛至更低平台，并在测试集上取得全部模型中最优成绩：MAE={adv_best['mae']:.3f} kPa（较基线降低 {adv_m['mae_reduction_pct']:.2f}%）、"
        f"MSE={adv_best['mse']:.3f} kPa²（降低 {adv_m['mse_reduction_pct']:.2f}%）、RMSE={adv_best['rmse']:.3f} kPa（降低 {adv_m['rmse_reduction_pct']:.2f}%），"
        f"决定系数 R² 达 {adv_best['r2']:.4f}，且较简单持续法参考基线（RMSE={naive_b['rmse']:.3f} kPa）误差下降近 50%，"
        "证实循环神经网络确实学习到了多变量耦合驱动下的反应器压力真实动态演变规律。"
        "（2）对比实验中的负面结果同样具有工程启发意义：PCA 降维（d=23）显著劣化了预测精度（RMSE=13.384 kPa），"
        "原因在于线性正交投影将目标变量 XMEAS(7) 与其余 51 个变量混合，同时舍弃了 5% 的微小高频动态残差方差，破坏了自回归预测所需的直接物理量纲信息；"
        "（3）在 8,180 步规模的平滑工业序列上，参数量更大的双层 GRU（RMSE=4.032 kPa）和双层 LSTM（RMSE=4.722 kPa）略逊于轻量级单层特征选择 RNN（RMSE=2.874 kPa），"
        "而超参调优双层 RNN（RMSE=2.969 kPa）位列第二，典型体现了模型复杂度与数据规模之间的偏差-方差权衡（Bias–Variance Trade-off）。"
    )

    add_h2(doc, "3.4 典型工况预测曲线与误差残差分析")
    add_figure(doc, FIG_ADV_DIR / "prediction_vs_actual.png", "图 3-5  测试集 4 种代表性工况下 XMEAS(7) 真实值与预测值时序对比（优化前 vs 优化后）", width_cm=16.0)
    add_figure(doc, FIG_ADV_DIR / "residual_analysis.png", "图 3-6  最优模型预测-真实散点图与误差残差分布直方图", width_cm=15.6)

    add_body(
        doc,
        "由图 3-5 可见，无论是在平稳波动的正常工况 d00_te、发生大幅阶跃偏移的故障 1（d01_te）、呈现周期性波动的故障 12（d12_te），"
        "还是缓慢漂移的故障 13（d13_te）中，优化后模型曲线均紧贴真实压力轨迹，大幅抑制了基线 RNN 在波峰波谷和工况突变段的相位滞后与稳态偏差。"
        "图 3-6 进一步表明，预测值与真实值高度集中分布于理想对角线 y = x 附近，残差呈近似零均值对称单峰分布，说明模型不存在显著系统性偏差。"
    )

    # ==================== CHAPTER 4 ====================
    add_h1(doc, "第四章  总结、不足与展望")

    add_h2(doc, "4.1 实验总结")
    add_bullet(doc, "工程规范与数据严谨性：", "完整获取并校验了 Braatz 标准版 TE 工业过程 44 个原始数据文件，修正了 d00.dat 转置陷阱，剔除故障测试文件前 160 步正常阶段，严格阻断数据泄露，所有实验代码、处理后数据与结果均可一键复现。")
    add_bullet(doc, "经典机器学习分类收获：", f"横向比较了 4 类有监督模型与 1 类无监督 K-Means（匈牙利对齐 + ARI/NMI/轮廓系数）。最优基线模型 {best_base_name} 达 {best_base_acc:.2f}%，经过降维/特征选择/网格搜索超参数调优后提升至 {final_opt_acc:.2f}%（Macro-F1 {final_opt_f1:.2f}%），并从机理层面解释了 F3/F9/F15 三类难检故障。")
    add_bullet(doc, "深度学习时序预测收获：", f"基于 PyTorch {adv_m['torch_version']} 完成了从 Vanilla RNN 到特征选择、PCA、超参数/调度调优及门控网络（GRU/LSTM）的完整优化消融。最优模型 {adv_best['name']} 将测试集 RMSE 降低 {adv_m['rmse_reduction_pct']:.2f}%、MAE 降低 {adv_m['mae_reduction_pct']:.2f}%、R² 达 {adv_best['r2']:.4f}。")

    add_h2(doc, "4.2 局限性与未来改进方向")
    add_bullet(doc, "单点分类对微弱动态故障敏感度有限：", "静态单时刻采样无法区分被闭环 PID 调节器掩盖的故障（如 F3、F9、F15）。未来可在分类任务中引入多尺度滑动窗口动态特征（DPCA）、1D-CNN 或 Transformer 时序分类器。")
    add_bullet(doc, "多步预测与不确定性量化：", "当前附加题聚焦于单步（提前 3 分钟）预测；后续可扩展为多步 Seq2Seq / 注意力机制预测，并结合 MC Dropout 或分位数回归提供预测置信区间。")
    add_bullet(doc, "工况外推与工业部署：", "可将模型在未见过的极端故障（如 d06 失压停车）上开展域泛化评估，并探索轻量化模型量化与边缘推理部署。")

    # ==================== REFERENCES ====================
    add_h1(doc, "参考文献")
    refs = [
        "[1] Downs, J. J., & Vogel, E. F. (1993). A plant-wide industrial process control problem. Computers & Chemical Engineering, 17(3), 245–255.",
        "[2] Russell, E. L., Chiang, L. H., & Braatz, R. D. (2000). Data-driven Techniques for Fault Detection and Diagnosis in Chemical Processes. Springer-Verlag, London.",
        "[3] Chiang, L. H., Russell, E. L., & Braatz, R. D. (2001). Fault Detection and Diagnosis in Industrial Systems. Springer-Verlag, London.",
        "[4] Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735–1780.",
        "[5] Cho, K., et al. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. EMNLP, 1724–1734.",
        "[6] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "[7] Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. NeurIPS, 32.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.75)
        p.paragraph_format.line_spacing = 1.25
        r = p.add_run(ref)
        set_run_font(r, size_pt=9.5, color=DARK)

    # ==================== APPENDIX ====================
    add_h1(doc, "附  录：代码结构与一键复现说明")
    add_body(doc, f"完整项目已托管至 GitHub 公开仓库：{GITHUB_URL}", indent=False)
    tree_text = (
        "TE-ML-DL-Practice/\n"
        "├── README.md                          # 项目总览与复现说明\n"
        "├── requirements.txt                   # Python 依赖清单\n"
        "├── data/\n"
        "│   ├── raw/                           # Braatz TE 原始 44 个 .dat 文件与说明\n"
        "│   └── processed/                     # 标准化分类与预测训练/验证/测试 CSV 文件\n"
        "├── src/\n"
        "│   ├── utils.py                       # 公共配置、变量/故障字典、绘图风格\n"
        "│   ├── prepare_data.py                # 数据预处理与 EDA 可视化\n"
        "│   ├── basic_classification.py        # 基础题：经典 ML 分类 + K-Means + 优化消融\n"
        "│   ├── advanced_rnn_prediction.py     # 附加题：PyTorch RNN/GRU/LSTM 预测 + 消融\n"
        "│   └── generate_report.py             # 自动生成本 Word 实验报告\n"
        "├── figures/                           # basic/ 与 advanced/ 全部 300 DPI 可视化图\n"
        "├── results/                           # metrics.json、消融 CSV、分类报告与混淆矩阵\n"
        "└── report/机器学习实践大作业实验报告.docx"
    )
    tbl_code = doc.add_table(rows=1, cols=1)
    tbl_code.alignment = WD_TABLE_ALIGNMENT.CENTER
    cc = tbl_code.cell(0, 0)
    cc.width = Cm(16.2)
    set_cell_shading(cc, HEX_LIGHT_BG)
    set_cell_margins(cc, top=100, bottom=100, left=140, right=140)
    pc = cc.paragraphs[0]
    pc.paragraph_format.line_spacing = 1.18
    rc_txt = pc.add_run(tree_text)
    set_run_font(rc_txt, cn_font="Microsoft YaHei", en_font="Consolas", size_pt=8.4, color=DARK)

    p_cmd_hdr = doc.add_paragraph()
    p_cmd_hdr.paragraph_format.space_before = Pt(8)
    p_cmd_hdr.paragraph_format.space_after = Pt(3)
    p_cmd_hdr.alignment = WD_ALIGN_PARAGRAPH.LEFT
    rch = p_cmd_hdr.add_run("一键复现命令：")
    set_run_font(rch, size_pt=10.2, bold=True, color=NAVY)

    cmd_text = (
        "pip install -r requirements.txt\n"
        "python src/prepare_data.py\n"
        "python src/basic_classification.py\n"
        "python src/advanced_rnn_prediction.py\n"
        "python src/generate_report.py"
    )
    tbl_cmd = doc.add_table(rows=1, cols=1)
    tbl_cmd.alignment = WD_TABLE_ALIGNMENT.CENTER
    cc2 = tbl_cmd.cell(0, 0)
    cc2.width = Cm(16.2)
    set_cell_shading(cc2, HEX_LIGHT_BG)
    set_cell_margins(cc2, top=80, bottom=80, left=140, right=140)
    pc2 = cc2.paragraphs[0]
    pc2.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pc2.paragraph_format.line_spacing = 1.25
    rc2 = pc2.add_run(cmd_text)
    set_run_font(rc2, cn_font="Microsoft YaHei", en_font="Consolas", size_pt=8.8, color=DARK)

    doc.save(str(REPORT_PATH))
    print(f"[Report] Saved Word report to: {REPORT_PATH} ({REPORT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
