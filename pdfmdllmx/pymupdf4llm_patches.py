"""
Patches for pymupdf4llm to fix compatibility issues.

This module monkey-patches pymupdf4llm to fix:
1. Missing TEXT_STRIKEOUT and TEXT_BOLD constants
2. IndexError in clean_tables when y_vals0 is empty

Import this module before using pymupdf4llm to apply the patches.
"""

import pymupdf
from pymupdf import mupdf


def patch_utils_extract_cells():
    """Patch the extract_cells function to use correct mupdf constants."""
    try:
        from pymupdf4llm.helpers import utils
        
        # Store original function
        _original_extract_cells = utils.extract_cells
        
        def patched_extract_cells(textpage, cell, markdown=False):
            """Patched version that uses mupdf.FZ_STEXT_* constants."""
            def in_cell(bbox, cell):
                return (
                    1
                    and bbox[0] >= cell[0]
                    and bbox[2] <= cell[2]
                    and bbox[1] >= cell[1]
                    and bbox[3] <= cell[3]
                )

            white_spaces = set([chr(i) for i in range(33)]) | {0xA0, 0x2002, 0x2003, 0x2009, 0x202F}
            
            text = ""
            for block in textpage.extractRAWDICT()["blocks"]:
                if block["type"] != 0:
                    continue
                for line in block["lines"]:
                    if text:  # must be a new line in the cell
                        if text.endswith("$"):
                            text += " "
                        elif text.endswith("$ "):
                            pass
                        else:
                            text += "<br>" if markdown else "\n"

                    # strikeout detection only works with horizontal text
                    horizontal = line["dir"] == (0, 1) or line["dir"] == (1, 0)

                    for span in line["spans"]:
                        sbbox = span["bbox"]
                        # only include chars with more than 50% bbox overlap
                        span_text = ""
                        for char in span["chars"]:
                            this_char = char["c"]
                            bbox = pymupdf.Rect(char["bbox"])
                            if abs(bbox & cell) > 0.5 * abs(bbox):
                                span_text += this_char
                            elif this_char in white_spaces:
                                span_text += " "

                        if not span_text:
                            continue  # skip empty span

                        if not markdown:  # no MD styling
                            text += span_text
                            continue

                        prefix = ""
                        suffix = ""
                        # FIX: Use mupdf constants instead of pymupdf
                        if horizontal and span["char_flags"] & mupdf.FZ_STEXT_STRIKEOUT:
                            prefix += "~~"
                            suffix = "~~" + suffix
                        if span["char_flags"] & mupdf.FZ_STEXT_BOLD:
                            prefix += "**"
                            suffix = "**" + suffix
                        if span["flags"] & pymupdf.TEXT_FONT_ITALIC:
                            prefix += "_"
                            suffix = "_" + suffix
                        if span["flags"] & pymupdf.TEXT_FONT_MONOSPACED:
                            prefix += "`"
                            suffix = "`" + suffix

                        if len(span["chars"]) > 2:
                            span_text = span_text.rstrip()

                        # if span continues previous styling: extend cell text
                        if (ls := len(suffix)) and text.endswith(suffix):
                            text = text[:-ls] + span_text + suffix
                        else:  # append the span with new styling
                            if not span_text.strip():
                                text += " "
                            else:
                                text += prefix + span_text + suffix

            return text.strip()
        
        # Apply patch
        utils.extract_cells = patched_extract_cells
        print("✓ Patched extract_cells function")
        
    except ImportError as e:
        print(f"Warning: Could not patch extract_cells: {e}")


def patch_clean_tables():
    """Patch the clean_tables function to handle empty y_vals0."""
    try:
        from pymupdf4llm.helpers import utils
        
        # We also need to store table_cleaner reference
        _original_table_cleaner = utils.table_cleaner
        
        def patched_clean_tables(page, blocks):
            """Patched version that handles empty lines list."""
            for i in range(len(page.layout_information)):
                if page.layout_information[i][4] != "table":
                    continue
                # re-classify some corner cases as "text"
                # the layout bbox as a Rect
                bbox = pymupdf.Rect(page.layout_information[i][:4])

                # lines in this bbox
                lines = [
                    l for b in blocks if b["type"] == 0 for l in b["lines"] if l["bbox"] in bbox
                ]
                y_vals0 = sorted(set(round(l["bbox"][3]) for l in lines))
                
                # FIX: Handle empty y_vals0
                if not y_vals0:
                    # No text lines, reclassify as text
                    page.layout_information[i][4] = "text"
                    continue
                    
                y_vals = [y_vals0[0]]
                for y in y_vals0[1:]:
                    if y - y_vals[-1] > 3:
                        y_vals.append(y)
                if len(y_vals) < 2:  # too few distinct line bottoms
                    # too few text lines to be a table
                    page.layout_information[i][4] = "text"
                    continue
                # our table minimum dimension, rows x cols, is 2 x 2
                mx_same_baseline = 1
                for y in y_vals:
                    count = len([l for l in lines if abs(y - l["bbox"][3]) <= 3])
                    if count > mx_same_baseline:
                        mx_same_baseline = count
                        break
                if mx_same_baseline < 2:
                    # too few text columns to be a table
                    page.layout_information[i][4] = "text"
                    continue
                # Call the original table_cleaner
                rc1, rc2 = _original_table_cleaner(page, blocks, page.layout_information[i])
                if rc1:
                    if not rc2:
                        page.layout_information[i] = rc1
                    else:
                        page.layout_information[i] = rc2
                        page.layout_information.insert(i, rc1)
                        i += 1
            return
        
        # Apply patch
        utils.clean_tables = patched_clean_tables
        print("✓ Patched clean_tables function")
        
    except ImportError as e:
        print(f"Warning: Could not patch clean_tables: {e}")


def patch_document_layout():
    """Patch the document_layout module to handle read-only row_count property."""
    try:
        from pymupdf4llm.helpers import document_layout, utils
        from pymupdf4llm.helpers.get_text_lines import get_raw_lines
        from pymupdf4llm.helpers.document_layout import LayoutBox, PageLayout, ParsedDocument
        from pymupdf4llm.helpers import check_ocr
        import pymupdf
        
        # Store original function
        _original_parse_document = document_layout.parse_document
        
        def patched_parse_document(
            doc,
            filename="",
            image_dpi=150,
            image_format="png",
            image_path="",
            pages=None,
        ):
            """Patched parse_document that handles row_count correctly."""
            
            # Most of this is copied from the original, with the fix for row_count
            document = ParsedDocument()
            document.filename = filename
            document.image_dpi = image_dpi
            document.image_format = image_format
            document.image_path = image_path
            document.pages = []  # FIX: Initialize pages list

            if isinstance(doc, str):
                mydoc = pymupdf.open(doc)
            else:
                mydoc = doc

            # Determine which pages to process
            page_filter = pages if pages else range(mydoc.page_count)
            if (
                not all(isinstance(p, int) for p in page_filter)
                or page_filter[-1] >= mydoc.page_count
            ):
                raise ValueError(f"Invalid page selection: {pages}")
                
            FLAGS = (
                0
                | pymupdf.TEXT_COLLECT_STYLES
                | pymupdf.TEXT_COLLECT_VECTORS
                | pymupdf.TEXT_PRESERVE_IMAGES
                | pymupdf.TEXT_ACCURATE_BBOXES
                | pymupdf.TEXT_MEDIABOX_CLIP
            )
            CHECK_OCR_TEXT = {"ignore-text"}
            
            for pno in page_filter:
                page = mydoc.load_page(pno)

                # check if this page should be OCR'd
                if document.use_ocr:
                    decision = check_ocr.should_ocr_page(page, dpi=600)
                else:
                    decision = {"should_ocr": False}
                if decision["should_ocr"]:
                    print(f"Performing OCR on {page.number=}[{page.number+1}]...")
                    pix = decision["pixmap"]
                    pdf_data = pix.pdfocr_tobytes()
                    ocr_pdf = pymupdf.open("pdf", pdf_data)
                    ocrpage = ocr_pdf[0]
                    ocrpage.add_redact_annot(ocrpage.rect)
                    ocrpage.apply_redactions(
                        images=pymupdf.PDF_REDACT_IMAGE_REMOVE,
                        graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                        text=pymupdf.PDF_REDACT_TEXT_NONE,
                    )
                    page.show_pdf_page(page.rect, ocr_pdf, 0)
                    ocr_pdf.close()
                    del ocr_pdf

                bboxlog = page.get_bboxlog()
                ocrpage = decision["should_ocr"] or (
                    set([b[0] for b in bboxlog if b[0] == "ignore-text"]) == CHECK_OCR_TEXT
                )
                textpage = page.get_textpage(flags=FLAGS)
                blocks = textpage.extractDICT()["blocks"]
                page.get_layout()
                utils.clean_pictures(page, blocks)
                utils.add_image_orphans(page, blocks)
                utils.clean_tables(page, blocks)
                page.layout_information = utils.find_reading_order(page.layout_information)

                # identify vector graphics to help find tables
                all_lines, all_boxes = utils.complete_table_structure(page)
                tbf = page.find_tables(
                    strategy="lines_strict", add_lines=all_lines, add_boxes=all_boxes
                )
                fulltext = [b for b in blocks if b["type"] == 0]
                words = [
                    {
                        "bbox": pymupdf.Rect(w[:4]),
                        "text": w[4],
                        "block_n": w[5],
                        "line_n": w[6],
                        "word_n": w[7],
                    }
                    for w in textpage.extractWORDS()
                ]
                links = page.get_links()
                pagelayout = PageLayout(
                    page_number=page.number + 1,
                    width=page.rect.width,
                    height=page.rect.height,
                    boxes=[],
                    ocrpage=ocrpage,
                    fulltext=fulltext,
                    words=words,
                    links=links,
                )
                for box in page.layout_information:
                    layoutbox = LayoutBox(*box)
                    clip = pymupdf.Rect(box[:4])

                    if layoutbox.boxclass in ("picture", "formula"):
                        pix = page.get_pixmap(clip=clip, dpi=document.image_dpi)
                        layoutbox.image = pix.tobytes(document.image_format)

                    elif layoutbox.boxclass == "table":
                        # FIX: Handle table row_count correctly
                        try:
                            table = [
                                tab
                                for tab in tbf.tables
                                if pymupdf.table._iou(tab.bbox, clip) > 0.6
                            ][0]
                            cells = [[c for c in row.cells] for row in table.rows]

                            if table.header.external:  # if the header is outside table
                                cells.insert(0, table.header.cells)  # insert a row
                                # FIX: Don't try to set row_count, use len(cells) instead

                            layoutbox.table = {
                                "bbox": list(table.bbox),
                                "row_count": len(cells),  # FIX: Use actual cell count
                                "col_count": table.col_count,
                                "cells": cells,
                                "extract": table.extract(),
                            }
                            layoutbox.table["markdown"] = utils.table_to_markdown(
                                textpage, layoutbox, markdown=True
                            )
                        except Exception as e:
                            print(f"table detection error '{e}'")
                            # table structure not detected: treat like an image
                            pix = page.get_pixmap(clip=clip, dpi=document.image_dpi)
                            layoutbox.image = pix.tobytes(document.image_format)
                            layoutbox.boxclass = "picture"
                    else:
                        # Handle text-like box classes
                        layoutbox.textlines = [
                            {"bbox": l[0], "spans": l[1]}
                            for l in get_raw_lines(
                                textpage=None,
                                blocks=pagelayout.fulltext,
                                clip=clip,
                                ignore_invisible=not ocrpage,
                            )
                        ]
                    pagelayout.boxes.append(layoutbox)
                document.pages.append(pagelayout)
            if mydoc != doc:
                mydoc.close()
            return document
        
        # Apply patch
        document_layout.parse_document = patched_parse_document
        print("✓ Patched parse_document function (row_count fix)")
        
    except ImportError as e:
        print(f"Warning: Could not patch document_layout: {e}")
    except Exception as e:
        print(f"Warning: Error while patching document_layout: {e}")


def apply_all_patches():
    """Apply all pymupdf4llm patches."""
    print("Applying pymupdf4llm compatibility patches...")
    patch_clean_tables()
    patch_utils_extract_cells()
    patch_document_layout()
    print("All patches applied successfully!")


# Auto-apply patches when module is imported
apply_all_patches()
