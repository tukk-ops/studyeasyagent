# 終端機家教

在 repo 根目錄開啟 PowerShell，準備 Python 環境。

```powershell
python -m venv aiagent/.venv
& aiagent/.venv/Scripts/python.exe -m pip install -r aiagent/requirements.txt
New-Item -ItemType Directory -Force aiagent/notes, aiagent/exams
```

將至少一份可選取文字的講義 PDF 放進 `aiagent/notes/`。若有考古題，放進 `aiagent/exams/`。設定目前 PowerShell 工作階段的 Gemini API 金鑰後啟動。

```powershell
$env:GEMINI_API_KEY = Read-Host "Gemini API key" -MaskInput
& aiagent/.venv/Scripts/python.exe aiagent/main.py
```

在 `你：` 後輸入問題，可以繼續追問。先問一個講義裡查得到的觀念，核對回答引用的檔名與頁碼，再問「那下一步呢？」。輸入 `exit` 離開。

第一次啟動會將講義文字送到 Gemini 產生向量。提問及相關講義片段也可能送到 Gemini。向量索引和弱點紀錄存放在本機的 `aiagent/`。新增或更換 PDF 後，若集合已建索引，請先將 `aiagent/chroma_db/gemini-embedding-001` 改名備份，再重新啟動建索引。
