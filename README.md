# RoboMunch – Backend Server 1

Local Flask backend for RoboMunch (EE471 Mini Project #4).

## Run

```powershell
$env:HF_TOKEN="hf_your_token_here"
python app.py
```

## Endpoints

- `GET  /test`         → health check
- `POST /paint`        → generate image from prompt
- `POST /chat`         → chat with SmolLM2

## Flutter Connection

Find your computer's local IP:
```powershell
ipconfig
```
Use `http://192.168.x.x:5000` in the Flutter app.
Both phone and computer must be on the same WiFi.
