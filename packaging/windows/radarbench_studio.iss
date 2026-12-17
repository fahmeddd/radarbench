; Inno Setup script: turns the PyInstaller one-folder build into one setup .exe.
;
; What a beginner gets: a normal Windows installer (Next, Next, Install) that puts
; RadarBench Studio in the Start menu, can add a desktop icon, and registers an
; uninstaller under Settings -> Apps. It installs for the current user only
; (no administrator password), into %LOCALAPPDATA%\Programs\RadarBench Studio.
;
; Build (on Windows, after `pyinstaller packaging/studio.spec`), from the repository root:
;   iscc /DAppVersion=0.3.0 packaging\windows\radarbench_studio.iss
; Output: release\RadarBenchStudio-<version>-windows-x64-setup.exe

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#define AppName "RadarBench Studio"
#define AppExe "RadarBenchStudio.exe"

[Setup]
; AppId identifies the app to Windows across versions (upgrades replace, not duplicate). Never change it.
AppId={{6F1B5C1E-7C0D-4B9E-9C55-2A7E1D3B8F41}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=RadarBench contributors
AppPublisherURL=https://github.com/fahmeddd/radarbench
AppSupportURL=https://github.com/fahmeddd/radarbench/issues
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SourceDir=..\..
OutputDir=release
OutputBaseFilename=RadarBenchStudio-{#AppVersion}-windows-x64-setup
SetupIconFile=packaging\icons\radarbench_studio.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
LicenseFile=LICENSE
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "dist\RadarBenchStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
