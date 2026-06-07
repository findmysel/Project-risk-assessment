"""
文档处理模块

支持多种文档格式的文本提取和处理：
- PDF文档
- Word文档 (.docx)
- 文本文件 (.txt)
- 扫描件OCR（可选）

论文要求: 处理1,247份文档
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import re


class DocumentProcessor:
    """
    文档处理器
    
    功能:
    - 多格式文档解析
    - 文本清洗
    - 元数据提取
    """
    
    def __init__(self, enable_ocr: bool = False):
        """
        初始化文档处理器
        
        Args:
            enable_ocr: 是否启用OCR识别
        """
        self.enable_ocr = enable_ocr
        self.supported_formats = ['.pdf', '.docx', '.doc', '.txt']
        
        if enable_ocr:
            try:
                import pytesseract
                from pdf2image import convert_from_path
                self.has_ocr = True
                print("[OK] OCR功能已启用")
            except ImportError:
                self.has_ocr = False
                print("⚠️  OCR依赖未安装，OCR功能不可用")
        else:
            self.has_ocr = False
    
    def process_file(self, file_path: str) -> Dict[str, Any]:
        """
        处理单个文件
        
        Args:
            file_path: 文件路径
            
        Returns:
            处理结果字典
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        # 根据文件类型选择处理方法
        suffix = path.suffix.lower()
        
        if suffix == '.pdf':
            text = self._process_pdf(file_path)
        elif suffix in ['.docx', '.doc']:
            text = self._process_word(file_path)
        elif suffix == '.txt':
            text = self._process_text(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {suffix}")
        
        # 清洗文本
        cleaned_text = self.clean_text(text)
        
        # 提取元数据
        metadata = self._extract_metadata(path, cleaned_text)
        
        return {
            'file_path': str(path),
            'file_name': path.name,
            'file_type': suffix,
            'text': cleaned_text,
            'metadata': metadata,
            'char_count': len(cleaned_text),
            'word_count': len(cleaned_text.split())
        }
    
    def _process_pdf(self, file_path: str) -> str:
        """
        处理PDF文件
        
        Args:
            file_path: PDF文件路径
            
        Returns:
            提取的文本
        """
        try:
            import PyPDF2
            
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            
            # 如果提取的文本太少且启用了OCR，尝试OCR
            if len(text.strip()) < 100 and self.has_ocr:
                print(f"  PDF文本提取较少，尝试OCR...")
                text = self._ocr_pdf(file_path)
            
            return text
            
        except ImportError:
            # 如果PyPDF2未安装，尝试使用pdfplumber
            try:
                import pdfplumber
                
                text = ""
                with pdfplumber.open(file_path) as pdf:
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
                
                return text
                
            except ImportError:
                raise ImportError("请安装PDF处理库: pip install PyPDF2 或 pip install pdfplumber")
    
    def _process_word(self, file_path: str) -> str:
        """
        处理Word文档
        
        Args:
            file_path: Word文件路径
            
        Returns:
            提取的文本
        """
        try:
            from docx import Document
            
            doc = Document(file_path)
            
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            
            # 提取表格内容
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        text += cell.text + " "
                    text += "\n"
            
            return text
            
        except ImportError:
            raise ImportError("请安装python-docx: pip install python-docx")
    
    def _process_text(self, file_path: str) -> str:
        """
        处理文本文件
        
        Args:
            file_path: 文本文件路径
            
        Returns:
            文本内容
        """
        # 尝试多种编码
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
        
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as file:
                    return file.read()
            except UnicodeDecodeError:
                continue
        
        raise ValueError(f"无法解码文件: {file_path}")
    
    def _ocr_pdf(self, file_path: str) -> str:
        """
        使用OCR处理PDF扫描件
        
        Args:
            file_path: PDF文件路径
            
        Returns:
            OCR识别的文本
        """
        if not self.has_ocr:
            return ""
        
        try:
            from pdf2image import convert_from_path
            import pytesseract
            
            # 转换PDF为图片
            images = convert_from_path(file_path)
            
            text = ""
            for i, image in enumerate(images):
                # OCR识别
                page_text = pytesseract.image_to_string(image, lang='chi_sim+eng')
                text += f"\n--- 第{i+1}页 ---\n{page_text}\n"
            
            return text
            
        except Exception as e:
            print(f"  OCR处理失败: {e}")
            return ""
    
    def clean_text(self, text: str) -> str:
        """
        清洗文本
        
        Args:
            text: 原始文本
            
        Returns:
            清洗后的文本
        """
        if not text:
            return ""
        
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)
        
        # 移除特殊字符（保留中文、英文、数字、基本标点）
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s\.,;:!?()（）、，。；：！？""''\-]', '', text)
        
        # 移除多余换行
        text = re.sub(r'\n+', '\n', text)
        
        # 去除首尾空白
        text = text.strip()
        
        return text
    
    def _extract_metadata(self, path: Path, text: str) -> Dict[str, Any]:
        """
        提取文档元数据
        
        Args:
            path: 文件路径
            text: 文档文本
            
        Returns:
            元数据字典
        """
        metadata = {
            'file_name': path.name,
            'file_size': path.stat().st_size,
            'file_type': path.suffix,
            'modified_time': path.stat().st_mtime
        }
        
        # 尝试从文件名推断类别
        name_lower = path.name.lower()
        
        if any(keyword in name_lower for keyword in ['安全', 'safety', '事故']):
            metadata['category'] = 'safety'
        elif any(keyword in name_lower for keyword in ['市场', 'market', '价格', 'price']):
            metadata['category'] = 'market'
        elif any(keyword in name_lower for keyword in ['环保', 'environment', '污染']):
            metadata['category'] = 'environment'
        elif any(keyword in name_lower for keyword in ['技术', 'technology', '工艺']):
            metadata['category'] = 'technology'
        elif any(keyword in name_lower for keyword in ['资源', 'resource', '储量', '品位']):
            metadata['category'] = 'resource'
        else:
            metadata['category'] = 'general'
        
        # 尝试从内容推断类别（如果文件名没有明确类别）
        if metadata['category'] == 'general' and text:
            text_sample = text[:1000].lower()
            
            category_keywords = {
                'safety': ['安全', '事故', '伤亡', '防护', '应急'],
                'market': ['市场', '价格', '供需', '贸易', '铜价'],
                'environment': ['环保', '污染', '排放', '废水', '废气'],
                'technology': ['技术', '工艺', '设备', '创新', '研发'],
                'resource': ['资源', '储量', '品位', '矿石', '地质']
            }
            
            max_count = 0
            best_category = 'general'
            
            for category, keywords in category_keywords.items():
                count = sum(1 for keyword in keywords if keyword in text_sample)
                if count > max_count:
                    max_count = count
                    best_category = category
            
            if max_count > 0:
                metadata['category'] = best_category
        
        return metadata
    
    def process_directory(self, 
                         directory: str,
                         recursive: bool = True,
                         file_pattern: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        批量处理目录中的文档
        
        Args:
            directory: 目录路径
            recursive: 是否递归处理子目录
            file_pattern: 文件名模式（如 "*.pdf"）
            
        Returns:
            处理结果列表
        """
        dir_path = Path(directory)
        
        if not dir_path.exists():
            raise FileNotFoundError(f"目录不存在: {directory}")
        
        # 收集文件
        files = []
        
        if recursive:
            for suffix in self.supported_formats:
                files.extend(dir_path.rglob(f"*{suffix}"))
        else:
            for suffix in self.supported_formats:
                files.extend(dir_path.glob(f"*{suffix}"))
        
        # 应用文件模式过滤
        if file_pattern:
            import fnmatch
            files = [f for f in files if fnmatch.fnmatch(f.name, file_pattern)]
        
        print(f"\n找到 {len(files)} 个文件")
        
        # 处理文件
        results = []
        failed = []
        
        for i, file_path in enumerate(files, 1):
            try:
                print(f"  处理 [{i}/{len(files)}]: {file_path.name}")
                result = self.process_file(str(file_path))
                results.append(result)
            except Exception as e:
                print(f"    [FAIL] 处理失败: {e}")
                failed.append({
                    'file_path': str(file_path),
                    'error': str(e)
                })
        
        print(f"\n[OK] 成功处理: {len(results)}/{len(files)}")
        if failed:
            print(f"[FAIL] 失败: {len(failed)}")
        
        return {
            'success': results,
            'failed': failed,
            'total': len(files),
            'success_count': len(results),
            'failed_count': len(failed)
        }


# 示例使用
if __name__ == "__main__":
    # 创建文档处理器
    processor = DocumentProcessor(enable_ocr=False)
    
    print("="*80)
    print("文档处理器测试")
    print("="*80)
    
    # 测试处理目录
    data_dir = "data/铜相关数据"
    
    if Path(data_dir).exists():
        print(f"\n处理目录: {data_dir}")
        results = processor.process_directory(data_dir, recursive=False)
        
        print(f"\n处理结果:")
        print(f"  总文件数: {results['total']}")
        print(f"  成功: {results['success_count']}")
        print(f"  失败: {results['failed_count']}")
        
        if results['success']:
            print(f"\n成功处理的文档:")
            for doc in results['success'][:5]:  # 显示前5个
                print(f"  - {doc['file_name']}")
                print(f"    类别: {doc['metadata']['category']}")
                print(f"    字数: {doc['word_count']}")
                print(f"    预览: {doc['text'][:100]}...")
                print()
    else:
        print(f"⚠️  目录不存在: {data_dir}")
        print("创建测试文本文件...")
        
        # 创建测试文件
        test_file = "test_document.txt"
        with open(test_file, 'w', encoding='utf-8') as f:
            f.write("这是一个测试文档。\n")
            f.write("铜矿开采需要注意安全生产。\n")
            f.write("市场价格波动影响企业收益。\n")
        
        result = processor.process_file(test_file)
        
        print(f"\n处理结果:")
        print(f"  文件名: {result['file_name']}")
        print(f"  类别: {result['metadata']['category']}")
        print(f"  字数: {result['word_count']}")
        print(f"  内容: {result['text']}")
        
        # 清理测试文件
        Path(test_file).unlink()
    
    print("\n" + "="*80)
    print("[OK] 文档处理器测试完成")
    print("="*80)
