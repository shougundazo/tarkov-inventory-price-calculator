; Inno Setup script for Tarkov Inventory Price Calculator
; Build via installer\build.ps1 (local) or the GitHub Actions release workflow.
; The app version is injected with /DMyAppVersion=<x.y.z>; it falls back below.

#define MyAppName "Tarkov Inventory Price Calculator"
#ifndef MyAppVersion
  #define MyAppVersion "0.1.0"
#endif
#define MyAppExeName "Main.exe"
#define MyAppPublisher "shougundazo"
#define MyAppURL "https://github.com/shougundazo/tarkov-inventory-price-calculator"

[Setup]
; Stable AppId so upgrades replace the same installation.
AppId={{A7C4E2F1-9B3D-4E8A-B6C5-1F2D3E4A5B6C}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
; Per-user install: no administrator rights, so auto-update can overwrite the exe.
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\TarkovInventoryPriceCalculator
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\{#MyAppExeName}
OutputDir=..\dist
OutputBaseFilename=TarkovInventoryPriceCalculator-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; Only the executable is shipped. Price data, item images and OCR models are
; downloaded into the user's app-data folder on first run.
Source: "Main.exe"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{userdesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
