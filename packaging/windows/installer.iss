; Inno Setup: the Windows installer. Installs for the current user, so it needs no administrator rights.
;   iscc /DVersion=1.11.0 packaging\windows\installer.iss
; The HD textures come from dist\textures (gfx/packgen.py makes them).
#ifndef Version
  #error Pass the version: /DVersion=x.y.z
#endif
#define Game "Starbound Horizons Remastered"

[Setup]
; Never change the AppId: it is how an update finds the installed game.
AppId={{6E0B1C52-6B0C-4C3E-9A57-5D1F0B7F2A91}
AppName={#Game}
AppVersion={#Version}
AppPublisher=Starbound Horizons
DefaultDirName={autopf}\{#Game}
DefaultGroupName={#Game}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
SetupIconFile=game.ico
UninstallDisplayIcon={app}\StarboundHorizons.exe
OutputDir=..\..\dist
OutputBaseFilename=StarboundHorizonsRemastered-{#Version}-windows-setup
Compression=lzma2/normal
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
SolidCompression=yes
WizardStyle=modern

[Types]
Name: full; Description: "With the high-resolution textures"
Name: compact; Description: "Without them (saves 2.4 GB)"
Name: custom; Description: "Custom"; Flags: iscustom

[Components]
Name: game; Description: "The game"; Types: full compact custom; Flags: fixed
Name: textures; Description: "High-resolution textures"; Types: full

[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[InstallDelete]
; An update replaces the libraries as a set.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\..\dist\StarboundHorizonsRemastered\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion; Components: game
Source: "..\..\dist\textures\*"; DestDir: "{app}\textures"; Flags: recursesubdirs ignoreversion; Components: textures

[Icons]
Name: "{autoprograms}\{#Game}"; Filename: "{app}\StarboundHorizons.exe"
Name: "{autodesktop}\{#Game}"; Filename: "{app}\StarboundHorizons.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\StarboundHorizons.exe"; Description: "{cm:LaunchProgram,{#Game}}"; Flags: nowait postinstall skipifsilent
; Saves and settings are in %APPDATA%\StarboundHorizonsRemastered and stay when the game is uninstalled.
