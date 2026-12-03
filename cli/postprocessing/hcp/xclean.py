from openpyxl import load_workbook

path = "/projects/p32903/Alex2/datasets/STU00225089/.clincal_notes/cgi_batch_latest.xlsx"  # Replace with your actual file path

wb = load_workbook(path)
ws = wb["Sheet1"]

col = next(c.column for c in ws[1] if c.value == "series_num")
ws.cell(row=30, column=col).value = 3

wb.save(path)