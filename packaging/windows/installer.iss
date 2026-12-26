; Inno Setup: the Windows installer. Installs for the current user, so it needs no administrator rights.
;   iscc /DVersion=1.10.1 packaging\windows\installer.iss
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
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[InstallDelete]
; An update replaces the libraries as a set.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\..\dist\StarboundHorizonsRemastered\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\{#Game}"; Filename: "{app}\StarboundHorizons.exe"
Name: "{autodesktop}\{#Game}"; Filename: "{app}\StarboundHorizons.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\StarboundHorizons.exe"; Description: "{cm:LaunchProgram,{#Game}}"; Flags: nowait postinstall skipifsilent
; Saves and settings are in %APPDATA%\StarboundHorizonsRemastered and stay when the game is uninstalled.
