; The installer: for this user only, so it needs no administrator. Its AppId is this game's own, apart from the original's.
[Setup]
AppId={{7B0B6B0E-52C5-4E0B-9C1D-0C4B8E6B6F2A}
AppName=Starbound Horizons Online
AppVersion={#Version}
DefaultDirName={localappdata}\Programs\Starbound Horizons Online
DefaultGroupName=Starbound Horizons Online
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile=..\build\icon.ico
UninstallDisplayIcon={app}\StarboundHorizonsOnline.exe
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\build\out\StarboundHorizonsOnline\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\Starbound Horizons Online"; Filename: "{app}\StarboundHorizonsOnline.exe"
Name: "{autodesktop}\Starbound Horizons Online"; Filename: "{app}\StarboundHorizonsOnline.exe"; Tasks: desktop

[Tasks]
Name: desktop; Description: "Put an icon on the desktop"; Flags: unchecked

[Run]
Filename: "{app}\StarboundHorizonsOnline.exe"; Description: "Play now"; Flags: nowait postinstall skipifsilent
