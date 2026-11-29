import os,hashlib,re,time
from logger_handler import logger
from path_tool import get_abs_path
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader,TextLoader


# ================= 用户上传文件的本地存储与读写 =================
UPLOAD_ROOT = "data/uploads"
MAX_READ_CHARS = 20000
_UNSAFE_NAME_CHARS = re.compile(r'[\\/:*?"<>|\r\n\t]')


def _safe_path_component(name:str)->str:           #过滤文件名中的路径分隔符与非法字符，防止路径穿越
    name=_UNSAFE_NAME_CHARS.sub("_",name).strip().strip(".")[:100]
    return name or "default"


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


def read_user_uploaded_file(user_id:str,filename:str,max_chars:int|None=MAX_READ_CHARS)->str:
    filepath=resolve_user_file(user_id,filename)
    if not os.path.isfile(filepath):
        raise FileNotFoundError(filename)

    with open(filepath,"rb") as f:
        raw=f.read()

    for encoding in ("utf-8-sig","gb18030"):
        try:
            text=raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text=raw.decode("utf-8",errors="replace")

    if max_chars is not None and len(text)>max_chars:
        text=text[:max_chars]+"\n……（内容过长，已截断，仅显示前面部分）"
    return text


def write_user_uploaded_file(user_id:str,filename:str,content:str)->str:
    filepath=resolve_user_file(user_id,filename)
    with open(filepath,"w",encoding="utf-8",newline="") as f:      #newline=""保持原样，避免增删换行影响精确替换
        f.write(content)
    logger.info(f"[文件处理]用户{user_id}的文件已被修改：{filepath}")
    return filepath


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



def get_file_md5_hex(filepath:str):               #获取文件的md5的十六进制字符串
    if not os.path.exists(filepath):
        logger.error(f"[md5计算]文件{filepath}不存在")
        return
    
    if not os.path.isfile(filepath):
        logger.error(f"[md5计算]路径{filepath}不是文件")
        return
    
    md5_obj=hashlib.md5()

    chunk_size=4096                              #4KB分片，避免文件过大

    try:
        with open(filepath,"rb") as f:          #分片后必须二进制读取
            while chunk := f.read(chunk_size):
                md5_obj.update(chunk)
            
            md5_hex=md5_obj.hexdigest()
            return md5_hex
    except Exception as e:
        logger.error(f"计算文件{filepath}md5失败,{str(e)}")
        return None



def listdir_with_allowed_type(path:str,allowed_types:tuple[str]):      #返回文件夹内的文件列表（允许的文件后缀）
    files=[]

    if not os.path.isdir(path):
        logger.error(f"路径{path}不是文件夹")
        return allowed_types
    
    for f in os.listdir(path):
        if(f.endswith(allowed_types)):
            files.append(os.path.join(path,f))
    
    return tuple(files)



def pdf_loader(filepath:str,password=None):
    return PyPDFLoader(
        file_path=filepath,
        mode="single",
        password=None,
    ).load()


def txt_loader(filepath:str):
    return TextLoader(
        file_path=filepath,
        encoding="utf-8"
    ).load()