# Models

OCR model files for item-label recognition (ocrs / rten):

```txt
models/
  text-detection.rten
  text-recognition.rten
```

They are downloaded automatically on first use (or during `Main.exe
--sync-assets`) from the ocrs project's public model host. No manual setup is
required. In release builds the models live next to the exe
(`dist\models\`); in debug builds they live in this folder.
