; Inno Setup: the Windows installer. Installs for the current user, so it needs no administrator rights.
;   iscc /DVersion=1.12.0 packaging\windows\installer.iss
; With /DUpdate too: the small update installer, without the HD textures (installed ones stay). The game downloads it
; from a private update server and runs it with /SILENT /relaunch=1 (net/updates.py).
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
#ifdef Update
OutputBaseFilename=StarboundHorizonsRemastered-{#Version}-windows-update
#else
OutputBaseFilename=StarboundHorizonsRemastered-{#Version}-windows-setup
#endif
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
; The same in both installers, so that an update keeps the choice made at first.
Name: game; Description: "The game"; Types: full compact custom; Flags: fixed
#ifdef Update
Name: textures; Description: "High-resolution textures (kept if installed, not in this installer)"; Types: full
#else
Name: textures; Description: "High-resolution textures"; Types: full
#endif

[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[InstallDelete]
; An update replaces the libraries as a set.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\..\dist\StarboundHorizonsRemastered\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion; Components: game
#ifndef Update
Source: "..\..\dist\textures\*"; DestDir: "{app}\textures"; Flags: recursesubdirs ignoreversion; Components: textures
#endif

[Icons]
Name: "{autoprograms}\{#Game}"; Filename: "{app}\StarboundHorizons.exe"
Name: "{autodesktop}\{#Game}"; Filename: "{app}\StarboundHorizons.exe"; Tasks: desktopicon

[Run]
; Saves and settings are in %APPDATA%\StarboundHorizonsRemastered and stay when the game is uninstalled.
Filename: "{app}\StarboundHorizons.exe"; Description: "{cm:LaunchProgram,{#Game}}"; Flags: nowait postinstall skipifsilent
Filename: "{app}\StarboundHorizons.exe"; Flags: nowait; Check: Relaunch

[Code]
{ Started by the game itself, to update it: wait until it has quit, and start it again afterwards. }
function Relaunch: Boolean;
begin
  Result := ExpandConstant('{param:relaunch|0}') = '1';
end;

{ Windows lets nobody write to a program that runs. }
function InUse(FileName: String): Boolean;
var
  Stream: TFileStream;
begin
  Result := False;
  if not FileExists(FileName) then
    exit;
  try
    Stream := TFileStream.Create(FileName, fmOpenReadWrite);
    Stream.Free;
  except
    Result := True;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Tries: Integer;
begin
  Result := '';
  if not Relaunch then
    exit;
  Tries := 0;
  while InUse(ExpandConstant('{app}\StarboundHorizons.exe')) do
  begin
    Tries := Tries + 1;
    if Tries > 120 then
    begin
      Result := 'The game is still running. Close it and start the update again.';
      exit;
    end;
    Sleep(500);
  end;
end;
