# VRAM paging check (TUNING.md): a process's dedicated and shared ("system memory used by the GPU") memory per GPU, from
# the Windows GPU counters. Shared beyond the pinned host buffers (a few hundred MiB) means WDDM moved allocations out of
# VRAM, and kernels touching them crawl: leave more room with --reserve-mib.
#   powershell -ExecutionPolicy Bypass -File tool\gpumem.ps1 [process name, default flashbang]
param([string]$Name = "flashbang")
$p = (Get-Process $Name -ErrorAction Stop | Select-Object -First 1).Id
Get-Counter '\GPU Process Memory(*)\Shared Usage', '\GPU Process Memory(*)\Dedicated Usage' |
  Select-Object -ExpandProperty CounterSamples |
  Where-Object { $_.InstanceName -like "pid_$($p)_*" -and $_.CookedValue -gt 0 } |
  ForEach-Object { "{0}  {1,-16} {2,8:N0} MiB" -f ($_.InstanceName -replace '^pid_\d+_luid_0x00000000_', 'adapter ' -replace '_phys_0$', ''), ($_.Path.Split('\')[-1]), ($_.CookedValue / 1MB) }
