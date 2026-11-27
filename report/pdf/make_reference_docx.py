"""Make the reference.docx used for report.docx from pandoc's default one.
  usage: python3 report/pdf/make_reference_docx.py OUT.docx
Changes: code in Courier New (pandoc's default Consolas is missing on many
non-Windows systems, which then fall back to a proportional font), and a
'Table Text' paragraph style (9 pt, tight spacing) that pdf/filter.lua applies
to table cells so wide tables fit the page without breaking words.
Also (fnn report): 11 pt body text, smaller headings, tighter paragraph spacing, and
2 cm page margins on US letter, so the report stays near its target length."""
import subprocess, sys, zipfile, io
out = sys.argv[1]
default = subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                         capture_output=True, check=True).stdout
src = zipfile.ZipFile(io.BytesIO(default))
TABLE_TEXT = (
    '<w:style w:type="paragraph" w:customStyle="1" w:styleId="TableText">'
    '<w:name w:val="Table Text" /><w:basedOn w:val="Normal" /><w:qFormat />'
    '<w:pPr><w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto" /></w:pPr>'
    '<w:rPr><w:sz w:val="18" /><w:szCs w:val="18" /></w:rPr></w:style>')
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
    for item in src.infolist():
        data = src.read(item.filename)
        if item.filename == "word/styles.xml":
            s = data.decode()
            assert "Consolas" in s and "</w:styles>" in s
            s = s.replace("Consolas", "Courier New").replace("</w:styles>", TABLE_TEXT + "</w:styles>")
            # 11 pt body (docDefaults is the first w:sz 24), headings 16/13/12 pt, 6 pt after paragraphs
            s = s.replace('<w:sz w:val="24" />\n        <w:szCs w:val="24" />', '<w:sz w:val="22" />\n        <w:szCs w:val="22" />', 1)
            s = s.replace('<w:spacing w:after="200" />', '<w:spacing w:after="120" />', 1)
            for old, new in (("40", "32"), ("32", "26"), ("28", "24")):
                s = s.replace(f'<w:sz w:val="{old}" />', f'<w:sz w:val="{new}" />', 1)
            data = s.encode()
        elif item.filename == "word/document.xml":
            d = data.decode()
            # pandoc copies the reference's (single) w:sectPr: add page size and margins to it
            PAGE = ('<w:pgSz w:w="12240" w:h="15840" />'
                    '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" '
                    'w:header="567" w:footer="567" w:gutter="0" />')
            assert d.count("<w:sectPr>") == 1
            d = d.replace("<w:sectPr>", "<w:sectPr>" + PAGE)
            data = d.encode()
        dst.writestr(item, data)
