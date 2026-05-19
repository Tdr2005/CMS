Write-Host "Installing Visual C++ Redistributable for PyTorch/YOLO..."
Invoke-WebRequest -Uri https://aka.ms/vs/17/release/vc_redist.x64.exe -OutFile vc_redist.x64.exe
Start-Process -FilePath "vc_redist.x64.exe" -ArgumentList "/install /quiet /norestart" -Wait
Write-Host "Visual C++ Redistributable check/installation completed."

Write-Host "Installing python dependencies..."
pip install -r requirements.txt

Write-Host "Starting CMS Pipeline and Web Server..."
python cms.py
