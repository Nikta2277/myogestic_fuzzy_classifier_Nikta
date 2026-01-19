param(
  [string]$RepoRoot = (Get-Location).Path
)

$onlinePy = Join-Path $RepoRoot "myogestic\gui\protocols\online.py"
if (-not (Test-Path $onlinePy)) {
  Write-Error "File not found: $onlinePy"
  exit 1
}

# Backup
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$bak = "$onlinePy.bak_$stamp"
Copy-Item $onlinePy $bak -Force
Write-Host "Backup created: $bak"

$text = Get-Content $onlinePy -Raw

$changed = $false

# -------------------------------
# (A) Patch _load_model output-system creation
# Replace:
# self._output_systems__dict = { k: v(...) for ... }
# with robust loop + logging
# -------------------------------

if ($text -match "Output systems created:") {
  Write-Host "Load-model patch already present (found 'Output systems created:'). Skipping (A)."
} else {
  $patternA = [regex]::new(
    "self\._output_systems__dict\s*=\s*\{\s*`r?`n\s*k:\s*v\(self\._main_window,\s*self\._model_interface\.model\.is_classifier\)\s*for\s*k,\s*v\s*in\s*current_output_map\.items\(\)\s*`r?`n\s*\}",
    [System.Text.RegularExpressions.RegexOptions]::Singleline
  )

  $replacementA = @"
self._output_systems__dict = {}

for k, cls in current_output_map.items():
    try:
        self._output_systems__dict[k] = cls(self._main_window, self._model_interface.model.is_classifier)
    except Exception as e:
        self._main_window.logger.print(
            f"Failed to create output system '{k}': {e}",
            LoggerLevel.ERROR,
        )

self._main_window.logger.print(
    f"Output systems created: {list(self._output_systems__dict.keys())}",
    LoggerLevel.INFO,
)
"@

  if ($patternA.IsMatch($text)) {
    $text = $patternA.Replace($text, $replacementA)
    Write-Host "Patched output-system creation in _load_model()."
    $changed = $true
  } else {
    Write-Warning "Could not find the exact dict-comprehension pattern in _load_model(). No change made for (A)."
    Write-Warning "If your code differs slightly, paste the exact block and I will adjust the regex."
  }
}

# -------------------------------
# (B) Remove the 'lazy init' block that calls _update_output_systems()
# It looks like:
#   # Ensure output systems exist (lazy init)
#   if len(self._output_systems__dict) == 0:
#       try: self._update_output_systems()
#       except: pass
#   if len(self._output_systems__dict) == 0:
#       ...
# We remove only the part that tries _update_output_systems().
# -------------------------------

$patternB = [regex]::new(
  "(?s)\s*#\s*Ensure output systems exist\s*\(lazy init\)\s*`r?`n\s*if\s+len\(self\._output_systems__dict\)\s*==\s*0:\s*`r?`n\s*try:\s*`r?`n\s*self\._update_output_systems\(\)\s*.*?`r?`n\s*except\s+Exception:\s*`r?`n\s*pass\s*`r?`n",
  [System.Text.RegularExpressions.RegexOptions]::Singleline
)

if ($patternB.IsMatch($text)) {
  $text = $patternB.Replace($text, "`r`n")
  Write-Host "Removed lazy-init block calling _update_output_systems() in online_emg_update()."
  $changed = $true
} else {
  Write-Host "No lazy-init block found (or already removed). Skipping (B)."
}

if ($changed) {
  Set-Content -Path $onlinePy -Value $text -Encoding UTF8
  Write-Host "Saved patched file: $onlinePy"
} else {
  Write-Host "No changes applied."
}

