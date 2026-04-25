# Navigate to the project folder
Set-Location -Path $PSScriptRoot

# Activate virtual environment
# If this gives an execution policy error, see note below
.\.venv\Scripts\Activate.ps1

# Run the RAG demo Python script
python rag_demo.py
