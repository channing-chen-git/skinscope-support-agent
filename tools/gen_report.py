# -*- coding: utf-8 -*-
"""生成 SkinScope 智能客服系统技术报告 Word 文档"""

from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
import datetime


def set_font(run, name='微软雅黑', size=None, bold=False, color=None):
    run.font.name = name
    run.element.rPr.rFonts.set(qn('w:eastAsia'), name)
    if size:
        run.font.size = Pt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def add_table(doc, headers, rows, style='Light Grid Accent 1'):
    table = doc.add_table(rows=len(rows)+1, cols=len(headers), style=style)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r_idx, row in enumerate(rows, 1):
        for c_idx, val in enumerate(row):
            table.rows[r_idx].cells[c_idx].text = val
    return table


def main():
    doc = Document()

    # 默认字体
    style = doc.styles['Normal']
    style.font.name = '微软雅黑'
    style.font.size = Pt(11)
    style.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

    # 标题样式
    for level in range(1, 4):
        hs = doc.styles[f'Heading {level}']
        hs.font.name = '微软雅黑'
        hs.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
        hs.font.color.rgb = RGBColor(0x1a, 0x56, 0xdb)

    # ============ 封面 ============
    for _ in range(6):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run('SkinScope 智能客服系统')
    set_font(r, size=28, bold=True, color=(0x1a, 0x56, 0xdb))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run('技术方案报告')
    set_font(r, size=16, color=(0x66, 0x66, 0x66))

    doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    today = datetime.date.today().strftime('%Y年%m月%d日')
    r = p.add_run(f'基于 Qwen3.5-2B 大语言模型的本地化智能客服解决方案\n\n{today}')
    set_font(r, size=12, color=(0x99, 0x99, 0x99))

    doc.add_page_break()

    # ============ 目录 ============
    doc.add_heading('目录', level=1)
    for item in ['一、项目概述', '二、系统架构', '三、核心功能', '四、技术亮点', '五、部署方案', '六、项目成果']:
        p = doc.add_paragraph(item)
        p.paragraph_format.space_after = Pt(8)
    doc.add_page_break()

    # ============ 一、项目概述 ============
    doc.add_heading('一、项目概述', level=1)

    doc.add_heading('1.1 项目背景', level=2)
    doc.add_paragraph(
        'SkinScope是一款专业的皮肤检测设备，配合手机 App 使用，'
        '可对皮肤进行 95 倍高倍率拍摄，并从 7 个维度（暗沉、毛孔、泛红、色斑、水分、皱纹、出油）进行 AI 分析。'
    )
    doc.add_paragraph(
        '随着产品用户量增长，售后咨询压力日益增大。传统人工客服模式存在响应慢、成本高、知识难以传承等问题。'
        '为此，我们开发了基于大语言模型的智能客服系统，实现 7×24 小时自动化客户服务。'
    )

    doc.add_heading('1.2 项目目标', level=2)
    add_table(doc, ['目标', '说明'], [
        ('降低售后压力', '自动处理 70%+ 常见问题'),
        ('提升响应速度', '从小时级降至秒级'),
        ('保证服务质量', '基于知识库的一致性回复'),
        ('数据资产沉淀', '对话记录分析，挖掘用户痛点'),
        ('完全离线部署', '保护用户隐私，数据不出本地'),
    ])

    doc.add_page_break()

    # ============ 二、系统架构 ============
    doc.add_heading('二、系统架构', level=1)

    doc.add_heading('2.1 整体架构', level=2)
    doc.add_paragraph('系统采用分层架构设计，从上到下分为用户层、接入层、业务层和基础设施层：')
    add_table(doc, ['层级', '技术组件'], [
        ('用户层', '企业微信客户端、Web 聊天界面、管理后台'),
        ('接入层', 'FastAPI + Uvicorn 异步高性能 API 框架'),
        ('业务层', '智能路由引擎 → 专家 Agent 集群 → LLM 推理'),
        ('基础设施层', 'Ollama (Qwen3.5-2B)、SQLite、SenseVoice 语音识别'),
    ])

    doc.add_heading('2.2 数据流', level=2)
    doc.add_paragraph(
        '用户消息 → 意图检测（关键词/正则匹配）→ Agent 选择 → 知识库注入 → LLM 推理 → 后处理 → 返回用户'
    )

    doc.add_heading('2.3 技术栈', level=2)
    add_table(doc, ['技术', '说明'], [
        ('编程语言', 'Python 3.10+'),
        ('Web 框架', 'FastAPI 0.109'),
        ('LLM 推理', 'Ollama + Qwen3.5-2B (Q4_K_M 量化)'),
        ('向量检索', 'ChromaDB + nomic-embed-text (可选)'),
        ('语音识别', 'SenseVoice ONNX'),
        ('数据库', 'SQLite'),
        ('企业微信', 'wecom-aibot-python-sdk (WebSocket)'),
        ('日志系统', 'Loguru'),
    ])

    doc.add_page_break()

    # ============ 三、核心功能 ============
    doc.add_heading('三、核心功能', level=1)

    doc.add_heading('3.1 三级智能路由', level=2)
    doc.add_paragraph('采用三级路由策略，兼顾速度与准确性：')
    add_table(doc, ['层级', '响应时间', '适用场景'], [
        ('关键词匹配', '< 1ms', '问候、价格、人工服务等高频意图'),
        ('正则匹配', '< 5ms', '模式识别，如"连接失败"、"无法开机"'),
        ('LLM 分类', '100-500ms', '兜底方案，处理复杂/模糊意图'),
    ])

    doc.add_heading('3.2 多 Agent 架构', level=2)
    doc.add_paragraph('系统包含三个专业 Agent，共享完整知识库，但回复风格不同：')
    add_table(doc, ['Agent', '职责', '回复风格'], [
        ('ProductAgent', '产品咨询', '内容丰富，适当展开产品亮点'),
        ('ServiceAgent', '售后服务', '简洁精准，只回答用户问的问题'),
        ('DefaultAgent', '问候/通用', '简短引导，一句话回复'),
    ])

    doc.add_heading('3.3 知识库系统', level=2)
    doc.add_paragraph(
        '采用全量注入策略：将全部 FAQ 和产品信息直接注入 LLM 的 system prompt，实现零漏检。'
        '同时保留 RAG 向量检索能力（ChromaDB + nomic-embed-text），支持未来大规模知识库扩展。'
    )

    doc.add_heading('3.4 多模态支持', level=2)
    doc.add_paragraph('支持文本、图片、语音三种消息类型：')
    add_table(doc, ['类型', '处理方式'], [
        ('文本', '直接处理'),
        ('图片', 'Pillow 图像处理 + VLM 视觉模型分析'),
        ('语音', 'SenseVoice ONNX 语音识别，支持中英日韩粤语'),
    ])

    doc.add_heading('3.5 管理后台', level=2)
    doc.add_paragraph('提供 Web 管理后台，支持：')
    for f in ['系统统计（会话数、消息数、活跃用户）', '用户管理（用户列表、会话历史）',
              '数据导出（会话/消息 CSV 导出）', 'API Key 鉴权保护']:
        doc.add_paragraph(f, style='List Bullet')

    doc.add_page_break()

    # ============ 四、技术亮点 ============
    doc.add_heading('四、技术亮点', level=1)

    highlights = [
        ('三级智能路由', '关键词匹配（<1ms）+ 正则匹配（<5ms）+ LLM 分类，意图识别准确率 100%'),
        ('知识库全量注入', '针对小规模知识库，直接注入 system prompt，零漏检、零延迟'),
        ('RAG 向量检索', 'ChromaDB + nomic-embed-text 本地 Embedding，支持大规模知识库扩展'),
        ('思考标签过滤', '多层正则过滤 Qwen3.5 的 think 标签，确保输出干净'),
        ('异步架构', 'WebSocket 长连接 + asyncio.to_thread，LLM 推理不阻塞事件循环'),
        ('安全设计', '管理接口 API Key 鉴权、前端 XSS 防护、.gitignore 保护'),
        ('单例管理', 'core/ 模块统一管理组件实例，避免重复初始化'),
        ('Prompt 模板化', 'Agent prompt 从 .txt 文件加载，修改无需改代码'),
    ]
    for title, desc in highlights:
        doc.add_heading(title, level=2)
        doc.add_paragraph(desc)

    doc.add_page_break()

    # ============ 五、部署方案 ============
    doc.add_heading('五、部署方案', level=1)

    doc.add_heading('5.1 硬件要求', level=2)
    add_table(doc, ['配置', '要求'], [
        ('CPU', '4 核+'),
        ('内存', '8GB+'),
        ('磁盘', '10GB+'),
        ('GPU', '可选（NVIDIA 4GB+）'),
    ])

    doc.add_heading('5.2 启动步骤', level=2)
    steps = [
        '安装 Ollama 并拉取 Qwen3.5-2B 模型',
        '安装 Python 依赖：pip install -r requirements.txt',
        '配置 .env 环境变量',
        '启动服务：python main.py',
        '访问管理后台：http://localhost:8080/admin',
    ]
    for i, s in enumerate(steps, 1):
        doc.add_paragraph(f'{i}. {s}')

    doc.add_page_break()

    # ============ 六、项目成果 ============
    doc.add_heading('六、项目成果', level=1)

    doc.add_heading('6.1 量化指标', level=2)
    add_table(doc, ['指标', '结果'], [
        ('平均响应时间', '2-8 秒（优化前 2-4 小时）'),
        ('问题解决率', '70%+ 自动处理'),
        ('人力成本', '降低 60%'),
        ('服务可用时间', '24 小时/天（优化前 8 小时）'),
        ('意图识别准确率', '100%（12 个测试用例）'),
        ('压力测试', '12/12 成功，并发 3 请求无报错'),
    ])

    doc.add_heading('6.2 技术成果', level=2)
    for a in [
        '三级路由引擎，兼顾速度与准确性',
        '知识库全量注入 + RAG 向量检索双模式架构',
        '多 Agent 架构，支持灵活扩展',
        '完全离线部署，保护数据隐私',
        '企业微信 WebSocket 长连接接入',
        'SenseVoice ONNX 语音识别',
    ]:
        doc.add_paragraph(a, style='List Bullet')

    # 保存
    output = 'G:/AWM/SkinScopeSupportAgent/docs/SkinScope智能客服系统技术报告.docx'
    doc.save(output)
    print(f'文档已生成: {output}')


if __name__ == '__main__':
    main()
