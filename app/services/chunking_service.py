import os
import fitz  # PyMuPDF
import tiktoken
from typing import List, Dict, Any, Tuple
from app.core.logging_config import logger
from app.core.exceptions import PDFParsingException
from app.models.schemas import Chunk


class DocumentSegment:
    """Represents an indivisible segment of text from the document (e.g., a paragraph or a table)."""
    def __init__(self, text: str, page_number: int, is_table: bool, token_count: int):
        self.text = text
        self.page_number = page_number
        self.is_table = is_table
        self.token_count = token_count


class ChunkingService:
    """Service to handle parsing PDF text segments and chunking them with token counts and table preservation."""

    def __init__(self):
        try:
            # Using cl100k_base tokenizer (standard for GPT-4 / GPT-3.5)
            self.encoding = tiktoken.get_encoding("cl100k_base")
            logger.info("Tiktoken encoder 'cl100k_base' initialized successfully")
        except Exception as e:
            self.encoding = None
            logger.warning(f"Failed to initialize tiktoken encoder. Using character estimation fallback: {e}")

    def estimate_tokens(self, text: str) -> int:
        """Calculates token counts using tiktoken or character count ratio fallback."""
        if not text:
            return 0
        if self.encoding:
            return len(self.encoding.encode(text))
        # Standard fallback: ~4 characters per token
        return max(1, len(text) // 4)

    @staticmethod
    def _format_as_markdown_table(table_data: List[List[str]]) -> str:
        """Converts a matrix of string cells into a clean Markdown table format."""
        if not table_data or not table_data[0]:
            return ""
        
        # Clean null values and newlines
        cleaned_rows = []
        for row in table_data:
            cleaned_rows.append([
                str(cell or "").replace("\n", " ").strip() 
                for cell in row
            ])
            
        # Determine max column widths for pretty printing
        col_widths = [
            max(len(cell) for cell in col) 
            for col in zip(*cleaned_rows)
        ]
        
        markdown_lines = []
        
        # Header Row
        header = "| " + " | ".join(
            cell.ljust(w) for cell, w in zip(cleaned_rows[0], col_widths)
        ) + " |"
        markdown_lines.append(header)
        
        # Separator Row
        separator = "|-" + "-|-".join(
            "-" * w for w in col_widths
        ) + "-|"
        markdown_lines.append(separator)
        
        # Body Rows
        for row in cleaned_rows[1:]:
            line = "| " + " | ".join(
                cell.ljust(w) for cell, w in zip(row, col_widths)
            ) + " |"
            markdown_lines.append(line)
            
        return "\n".join(markdown_lines)

    def _block_intersects_table(self, block_rect: fitz.Rect, table_rects: List[fitz.Rect]) -> bool:
        """Determines if a text block's bounding box intersects significantly with any table bounding boxes."""
        for tr in table_rects:
            # Overlap check
            intersection = tr & block_rect
            if not intersection.is_empty:
                # If overlap area is more than 20% of block rect area, count it as inside table
                if block_rect.get_area() > 0 and (intersection.get_area() / block_rect.get_area()) > 0.2:
                    return True
        return False

    def extract_segments(self, file_path: str) -> List[DocumentSegment]:
        """
        Parses a PDF page-by-page, separates table layouts from regular text blocks,
        and returns a chronological list of DocumentSegment objects.
        """
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            raise FileNotFoundError(f"File not found: {file_path}")
            
        logger.info(f"Extracting segment blocks from PDF: {file_path}")
        segments = []
        
        try:
            with fitz.open(file_path) as doc:
                for page_idx, page in enumerate(doc):
                    page_number = page_idx + 1
                    
                    # 1. Find all tables on the page
                    tables = page.find_tables()
                    table_rects = [t.rect for t in tables]
                    
                    # 2. Extract regular text blocks
                    blocks = page.get_text("blocks")
                    
                    page_elements = []
                    
                    # Filter out text blocks that fall inside any table's coordinates
                    for b in blocks:
                        rect = fitz.Rect(b[0], b[1], b[2], b[3])
                        text_content = b[4].strip()
                        
                        if not text_content:
                            continue
                            
                        if not self._block_intersects_table(rect, table_rects):
                            # Regular text block
                            page_elements.append({
                                "type": "text",
                                "y0": b[1],
                                "content": text_content
                            })
                    
                    # Process tables on the page
                    for t in tables:
                        table_data = t.extract()
                        md_table = self._format_as_markdown_table(table_data)
                        if md_table.strip():
                            page_elements.append({
                                "type": "table",
                                "y0": t.rect.y0,
                                "content": md_table
                            })
                    
                    # Sort elements based on vertical y0 coordinate to preserve page reading flow
                    page_elements.sort(key=lambda x: x["y0"])
                    
                    # Create segments
                    for element in page_elements:
                        is_table = (element["type"] == "table")
                        content = element["content"]
                        tokens = self.estimate_tokens(content)
                        
                        segments.append(
                            DocumentSegment(
                                text=content,
                                page_number=page_number,
                                is_table=is_table,
                                token_count=tokens
                            )
                        )
                
            logger.info(f"Successfully extracted {len(segments)} segments from {file_path}")
            return segments
            
        except Exception as e:
            logger.error(f"Error extracting segments from {file_path}: {str(e)}", exc_info=True)
            raise PDFParsingException(str(e))

    def split_into_chunks(self, file_path: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[Chunk]:
        """
        Groups document segments into token-bounded chunks with overlapping context.
        Ensures table segments (is_table=True) are never split across chunks.
        
        Args:
            file_path: Path to the PDF file.
            chunk_size: Target token size limit per chunk.
            chunk_overlap: Target overlap token size limit.
            
        Returns:
            A list of Chunk Pydantic schemas.
        """
        if chunk_size <= chunk_overlap:
            raise ValueError(f"chunk_size ({chunk_size}) must be greater than chunk_overlap ({chunk_overlap})")

        segments = self.extract_segments(file_path)
        if not segments:
            logger.info("No segments extracted. Returning empty chunk list.")
            return []

        chunks = []
        current_segments = []
        current_tokens = 0
        
        filename = os.path.basename(file_path)
        
        for idx, segment in enumerate(segments):
            # If adding the next segment exceeds chunk size, we finalize the current chunk
            if current_segments and (current_tokens + segment.token_count) > chunk_size:
                # Build the chunk
                chunk_id = f"{filename}_chunk_{len(chunks) + 1}"
                chunk_text = "\n\n".join(s.text for s in current_segments)
                page_numbers = sorted(list(set(s.page_number for s in current_segments)))
                
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        page_numbers=page_numbers,
                        text=chunk_text,
                        estimated_tokens=current_tokens
                    )
                )
                
                # Create overlap buffer
                overlap_segments = []
                overlap_tokens = 0
                
                # Traverse backward from the current segment index to fetch previous segments for overlap
                back_idx = idx - 1
                while back_idx >= 0 and (overlap_tokens + segments[back_idx].token_count) <= chunk_overlap:
                    overlap_segments.insert(0, segments[back_idx])
                    overlap_tokens += segments[back_idx].token_count
                    back_idx -= 1
                
                current_segments = overlap_segments
                current_tokens = overlap_tokens
                
            # Append the current segment to the active chunk
            current_segments.append(segment)
            current_tokens += segment.token_count

        # Finalize the last chunk
        if current_segments:
            chunk_id = f"{filename}_chunk_{len(chunks) + 1}"
            chunk_text = "\n\n".join(s.text for s in current_segments)
            page_numbers = sorted(list(set(s.page_number for s in current_segments)))
            
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    page_numbers=page_numbers,
                    text=chunk_text,
                    estimated_tokens=current_tokens
                )
            )

        logger.info(f"Document {filename} split into {len(chunks)} chunks.")
        return chunks
