param(
    [string]$Sdk = $env:ANDROID_HOME,
    [string]$Platform = 'android-35',
    [string]$BuildTools = '35.0.0',
    [string]$Output = (Join-Path $env:TEMP 'maacourse-editor-lab'),
    [string]$AndroidJar,
    [string]$ResourceArchive,
    [string]$Aapt2,
    [string]$D8Jar,
    [string]$ApkSigner
)

$ErrorActionPreference = 'Stop'
if (-not $AndroidJar) { $AndroidJar = Join-Path $Sdk "platforms/$Platform/android.jar" }
if (-not $ResourceArchive) { $ResourceArchive = $AndroidJar }
if (-not $Aapt2) { $Aapt2 = Join-Path $Sdk "build-tools/$BuildTools/aapt2.exe" }
if (-not $ApkSigner) { $ApkSigner = Join-Path $Sdk "build-tools/$BuildTools/apksigner.bat" }
if ($D8Jar) {
    $java = Join-Path (Split-Path (Get-Command javac).Source) 'java.exe'
    $dexCommand = @($java, '-cp', $D8Jar, 'com.android.tools.r8.D8')
} else {
    $dexCommand = @(Join-Path $Sdk "build-tools/$BuildTools/d8.bat")
}

function Invoke-BuildTool([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe exited with $LASTEXITCODE" }
}

$classes = Join-Path $Output 'classes'
New-Item -ItemType Directory -Force $Output, $classes | Out-Null
$sources = @(Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.java' | ForEach-Object FullName)
$sources += Join-Path (Split-Path $PSScriptRoot) 'QuizInput.java'
Invoke-BuildTool javac (@('--release', '8', '-encoding', 'UTF-8', '-cp', $AndroidJar, '-d', $classes) + $sources)
$classFiles = @(Get-ChildItem -LiteralPath $classes -Recurse -Filter '*.class' | ForEach-Object FullName)
$dexArguments = @($dexCommand | Select-Object -Skip 1)
Invoke-BuildTool $dexCommand[0] ($dexArguments + @('--lib', $AndroidJar, '--min-api', '26', '--output', $Output) + $classFiles)

$unsigned = Join-Path $Output 'editor-lab-unsigned.apk'
$apk = Join-Path $Output 'editor-lab.apk'
$resources = Join-Path $Output 'editor-lab-resources.zip'
Invoke-BuildTool $Aapt2 @('compile', '--dir', (Join-Path $PSScriptRoot 'res'), '-o', $resources)
Invoke-BuildTool $Aapt2 @('link', '-I', $ResourceArchive, '--manifest', (Join-Path $PSScriptRoot 'AndroidManifest.xml'),
    '-R', $resources, '-A', (Join-Path $PSScriptRoot 'assets'), '-o', $unsigned)
Invoke-BuildTool jar @('uf', $unsigned, '-C', $Output, 'classes.dex')
$key = Join-Path $Output 'editor-lab.p12'
if (-not (Test-Path -LiteralPath $key)) {
    Invoke-BuildTool keytool @('-genkeypair', '-keystore', $key, '-storepass', 'android', '-keypass', 'android',
        '-alias', 'editorlab', '-keyalg', 'RSA', '-validity', '3650', '-dname', 'CN=MaaCourse Editor Lab')
}
Invoke-BuildTool $ApkSigner @('sign', '--ks', $key, '--ks-pass', 'pass:android', '--ks-key-alias', 'editorlab',
    '--out', $apk, $unsigned)
Write-Output $apk
