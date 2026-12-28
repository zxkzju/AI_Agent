import io, os, re, tempfile, time
from contextlib import contextmanager
from logger_handler import logger
from path_tool import get_abs_path


# ================= 用户上传文件的本地存储与读写 =================
UPLOAD_ROOT = "data/uploads"
MAX_READ_CHARS = 20000
_UNSAFE_NAME_CHARS = re.compile(r'[\\/:*?"<>|\r\n\t]')


def _safe_path_component(name:str)->str:           #过滤文件名中的路径分隔符与非法字符，防止路径穿越
    name=_UNSAFE_NAME_CHARS.sub("_",name).strip().rstrip(". ")
    if len(name)>100:
        # 超长文件名截断 stem，保住扩展名，否则读取时无法按类型解析
        stem,ext=os.path.splitext(name)
        name=stem[:100-len(ext)]+ext if 0<len(ext)<=20 else name[:100]
    if not name or name.strip(".")=="":
        return "default"
    return name


def get_user_upload_dir(user_id:str)->str:
    upload_dir=os.path.join(get_abs_path(UPLOAD_ROOT),_safe_path_component(user_id))
    os.makedirs(upload_dir,exist_ok=True)
    return upload_dir


def resolve_user_file(user_id:str,filename:str)->str:
    upload_dir=os.path.abspath(get_user_upload_dir(user_id))
    filepath=os.path.abspath(os.path.join(upload_dir,_safe_path_component(os.path.basename(filename))))
    if os.path.commonpath([filepath,upload_dir])!=upload_dir:
        raise ValueError(f"非法文件名：{filename}")
    return filepath


def save_uploaded_file(user_id:str,filename:str,data:bytes)->str:
    filepath=resolve_user_file(user_id,filename)
    with open(filepath,"wb") as f:
        f.write(data)
    logger.info(f"[文件处理]用户{user_id}上传的文件已保存到{filepath}")
    return filepath


def list_user_uploaded_files(user_id:str)->list[dict]:
    upload_dir=get_user_upload_dir(user_id)
    items=[]
    for name in sorted(os.listdir(upload_dir)):
        filepath=os.path.join(upload_dir,name)
        if os.path.isfile(filepath):
            stat=os.stat(filepath)
            items.append({"name":name,"path":filepath,"size":stat.st_size,"mtime":stat.st_mtime})
    return items


# ================= 文档解析与生成（文本 / Word / PDF） =================

def _detect_encoding(raw:bytes)->str:
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    for encoding in ("utf-8","gb18030"):
        try:
            raw.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    return "utf-8"


def _decode_bytes(raw:bytes)->str:
    return raw.decode(_detect_encoding(raw),errors="replace")


def _pdf_bytes_to_text(data:bytes)->str:
    from pypdf import PdfReader
    reader=PdfReader(io.BytesIO(data))
    parts=[]
    for page in reader.pages:
        try:
            text=page.extract_text() or ""
        except Exception:
            text=""
        if text.strip():
            parts.append(text)
    return "\n".join(parts)


def _docx_document_to_text(doc)->str:
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    lines=[]
    for child in doc.element.body.iterchildren():
        if child.tag==qn("w:p"):
            lines.append(Paragraph(child,doc).text)
        elif child.tag==qn("w:tbl"):
            for row in Table(child,doc).rows:
                cells=[c.text.strip().replace("\n"," ") for c in row.cells]
                lines.append("\t".join(cells))
    return "\n".join(lines)


def _docx_bytes_to_text(data:bytes)->str:
    from docx import Document
    return _docx_document_to_text(Document(io.BytesIO(data)))


def _word_com_available()->bool:
    try:
        import win32com.client  # noqa: F401
        return True
    except ImportError:
        return False


@contextmanager
def _word_app():
    import pythoncom
    import win32com.client
    pythoncom.CoInitialize()
    word=None
    try:
        word=win32com.client.DispatchEx("Word.Application")
        word.Visible=False
        word.DisplayAlerts=0
        yield word
    finally:
        if word is not None:
            try:
                word.Quit()
            except Exception:
                pass
        pythoncom.CoUninitialize()


def _doc_file_to_text(filepath:str)->str:
    # 老式二进制 .doc 只能借 Word 解析
    if not _word_com_available():
        raise ValueError("解析 .doc 需要本机安装 Word 和 pywin32，请将文件另存为 .docx 后重试。")
    with _word_app() as word:
        doc=word.Documents.Open(filepath,False,True)   # ReadOnly=True
        try:
            text=doc.Content.Text
        finally:
            doc.Close(False)
    return text.replace("\r","\n").replace("\x07","\t").replace("\x0b","\n").replace("\x0c","\n")


def extract_text_from_bytes(filename:str,data:bytes)->str:
    # 按扩展名提取纯文本；docx/pdf 直接从内存解析，.doc 需要临时文件+Word
    ext=os.path.splitext(filename)[1].lower()
    if ext==".pdf":
        return _pdf_bytes_to_text(data)
    if ext in (".docx",".docm"):
        return _docx_bytes_to_text(data)
    if ext==".doc":
        tmp=tempfile.NamedTemporaryFile(suffix=".doc",delete=False)
        try:
            tmp.write(data)
            tmp.close()
            return _doc_file_to_text(tmp.name)
        finally:
            try:
                os.remove(tmp.name)
            except OSError:
                pass
    return _decode_bytes(data)


def _docx_replace_with_python_docx(filepath:str,old_text:str,new_text:str)->int:
    # Word COM 不可用时的降级方案：run 级替换；跨 run 的命中会整段重建（该段落局部格式丢失）
    from docx import Document
    doc=Document(filepath)
    total_count=0

    def iter_paragraphs():
        yield from doc.paragraphs
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    yield from cell.paragraphs

    for p in iter_paragraphs():
        if old_text not in p.text:
            continue

        # ── 第 1 步：按 run 做精确替换，只计数当前 run 内的命中 ──
        found_in_runs = False
        for run in p.runs:
            if old_text in run.text:
                n = run.text.count(old_text)
                total_count += n
                run.text = run.text.replace(old_text, new_text)
                found_in_runs = True

        # ── 第 2 步：处理跨 run 文本（旧逻辑保留但不重复计数） ──
        if old_text in p.text and not found_in_runs:
            # 说明 old_text 跨越了 run 边界，单个 run 内没有完整匹配
            merged = p.text.replace(old_text, new_text)
            if p.runs:
                p.runs[0].text = merged
                for run in p.runs[1:]:
                    run.text = ""
            else:
                p.add_run(merged)
            # 此处不再次计数——上面已统计过 run 级命中，跨 run 部分难以精确计数
            total_count += 1  # 保守计为一次

    if total_count:
        doc.save(filepath)
    return total_count


def _word_file_replace(filepath:str,old_text:str,new_text:str)->int:
    # 通过 Word 的查找替换原地修改，最大限度保留原格式（.doc/.docx 通用）
    with _word_app() as word:
        doc=word.Documents.Open(filepath)
        try:
            count=doc.Content.Text.replace("\r","\n").count(old_text)
            if count:
                find=doc.Content.Find
                find.ClearFormatting()
                find.Replacement.ClearFormatting()
                # FindText, MatchCase, MatchWholeWord, MatchWildcards, MatchSoundsLike,
                # MatchAllWordForms, Forward, Wrap(wdFindContinue), Format, ReplaceWith, Replace(wdReplaceAll)
                find.Execute(old_text,True,False,False,False,False,True,1,False,new_text,2)
                doc.Save()
            return count
        finally:
            doc.Close(False)


def _docx_write_text(filepath:str,content:str):
    # 整体重建 docx：普通行成段落，Markdown 风格的 #/##/### 行成标题
    from docx import Document
    doc=Document()
    for line in content.split("\n"):
        stripped=line.rstrip()
        if stripped.startswith("### "):
            doc.add_heading(stripped[4:].strip(),level=3)
        elif stripped.startswith("## "):
            doc.add_heading(stripped[3:].strip(),level=2)
        elif stripped.startswith("# "):
            doc.add_heading(stripped[2:].strip(),level=1)
        else:
            doc.add_paragraph(stripped)
    doc.save(filepath)


def _doc_write_text(filepath:str,content:str):
    if not _word_com_available():
        raise ValueError("写入 .doc 需要本机安装 Word 和 pywin32，请改用 .docx 或文本格式。")
    with _word_app() as word:
        doc=word.Documents.Open(filepath)
        try:
            doc.Content.Text=content.replace("\n","\r")
            doc.Save()
        finally:
            doc.Close(False)


def _write_pdf_text(filepath:str,content:str):
    # 将纯文本重新排版生成 PDF（中文用 reportlab 内置 CID 字体 STSong-Light）
    from xml.sax.saxutils import escape
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.platypus import Paragraph as RlParagraph
    from reportlab.platypus import SimpleDocTemplate, Spacer

    try:
        pdfmetrics.getFont("STSong-Light")
    except Exception:
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))

    style=ParagraphStyle("body",fontName="STSong-Light",fontSize=11,leading=17,wordWrap="CJK")
    doc=SimpleDocTemplate(
        filepath,pagesize=A4,
        leftMargin=20*mm,rightMargin=20*mm,topMargin=20*mm,bottomMargin=20*mm,
    )
    story=[]
    for line in content.split("\n"):
        if line.strip():
            story.append(RlParagraph(escape(line),style))
        else:
            story.append(Spacer(1,8))
    if not story:
        story.append(RlParagraph("（空文件）",style))
    doc.build(story)


def read_user_uploaded_file(user_id:str,filename:str,max_chars:int|None=MAX_READ_CHARS)->str:
    filepath=resolve_user_file(user_id,filename)
    if not os.path.isfile(filepath):
        raise FileNotFoundError(filename)

    ext=os.path.splitext(filename)[1].lower()
    if ext in (".pdf",".docx",".docm"):
        with open(filepath,"rb") as f:
            text=extract_text_from_bytes(filename,f.read())
    elif ext==".doc":
        text=_doc_file_to_text(filepath)
    else:
        with open(filepath,"rb") as f:
            text=_decode_bytes(f.read())

    if max_chars is not None and len(text)>max_chars:
        text=text[:max_chars]+"\n……（内容过长，已截断，仅显示前面部分）"
    return text


def write_user_uploaded_file(user_id:str,filename:str,content:str)->str:
    filepath=resolve_user_file(user_id,filename)
    ext=os.path.splitext(filename)[1].lower()
    if ext==".docx":
        _docx_write_text(filepath,content)
    elif ext==".pdf":
        _write_pdf_text(filepath,content)
    elif ext==".doc":
        _doc_write_text(filepath,content)
    else:
        with open(filepath,"w",encoding="utf-8",newline="") as f:      #newline=""保持原样，避免增删换行影响精确替换
            f.write(content)
    logger.info(f"[文件处理]用户{user_id}的文件已被修改：{filepath}")
    return filepath


def replace_in_user_file(user_id:str,filename:str,old_text:str,new_text:str)->tuple[int,str]:
    # 返回 (替换处数, 说明)；Word 保住原格式，PDF 只能全文重排
    filepath=resolve_user_file(user_id,filename)
    if not os.path.isfile(filepath):
        raise FileNotFoundError(filename)

    ext=os.path.splitext(filename)[1].lower()
    if ext in (".docx",".doc"):
        if _word_com_available():
            try:
                count=_word_file_replace(filepath,old_text,new_text)
                note="已通过 Word 原地替换，原格式保留。"
            except Exception as e:
                if ext==".doc":
                    raise ValueError(f"修改 .doc 失败：{e}。建议另存为 .docx 后重试。")
                count=_docx_replace_with_python_docx(filepath,old_text,new_text)
                note="未能调用 Word，已用 python-docx 替换，跨样式的文本可能丢失局部格式。"
        else:
            if ext==".doc":
                raise ValueError("修改 .doc 需要本机安装 Word 和 pywin32，请另存为 .docx 后重试。")
            count=_docx_replace_with_python_docx(filepath,old_text,new_text)
            note="已用 python-docx 替换，跨样式的文本可能丢失局部格式。"
        if count:
            logger.info(f"[文件处理]用户{user_id}的文件{filename}已替换{count}处（Word）")
        return count,note

    if ext==".pdf":
        with open(filepath,"rb") as f:
            text=_pdf_bytes_to_text(f.read())
        count=text.count(old_text)
        if count:
            _write_pdf_text(filepath,text.replace(old_text,new_text))
            logger.info(f"[文件处理]用户{user_id}的PDF {filename}已替换{count}处并重新生成")
        return count,"PDF 不支持原地编辑：已提取全文替换后重新生成同名 PDF，原版式会丢失。"

    with open(filepath,"rb") as f:
        raw=f.read()
    encoding=_detect_encoding(raw)
    text=raw.decode(encoding,errors="replace")
    count=text.count(old_text)
    if count:
        new_content=text.replace(old_text,new_text)
        try:
            data=new_content.encode(encoding)
        except UnicodeEncodeError:
            # 新文本超出原编码字符集时退回 UTF-8，避免写丢失败
            encoding="utf-8"
            data=new_content.encode(encoding)
        with open(filepath,"wb") as f:
            f.write(data)
        logger.info(f"[文件处理]用户{user_id}的文件{filename}已替换{count}处")
    return count,""


def delete_user_uploaded_file(user_id:str,filename:str)->bool:
    filepath=resolve_user_file(user_id,filename)
    if not os.path.isfile(filepath):
        return False
    os.remove(filepath)
    logger.info(f"[文件处理]用户{user_id}删除了文件：{filepath}")
    return True


IMAGE_SUBDIR=".images"

def save_user_image(user_id:str,filename:str,data:bytes)->str:
    #聊天图片放在上传目录的 .images 子目录下，不出现在“我的文件”列表里
    image_dir=os.path.join(get_user_upload_dir(user_id),IMAGE_SUBDIR)
    os.makedirs(image_dir,exist_ok=True)
    ext=os.path.splitext(filename)[1].lower()
    if ext not in (".png",".jpg",".jpeg",".webp"):
        ext=".png"
    rel_name=f"{int(time.time()*1000)}_{_safe_path_component(os.path.splitext(os.path.basename(filename))[0])}{ext}"
    filepath=os.path.join(image_dir,rel_name)
    with open(filepath,"wb") as f:
        f.write(data)
    logger.info(f"[文件处理]用户{user_id}的聊天图片已保存到：{filepath}")
    return rel_name


def resolve_user_image(user_id:str,rel_name:str)->str:
    return os.path.join(get_user_upload_dir(user_id),IMAGE_SUBDIR,os.path.basename(rel_name))
