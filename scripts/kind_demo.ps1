<#
.SYNOPSIS
    Local kind demo for Nebula: build the image, load it into a kind cluster,
    deploy with Helm, and smoke-test /predict from inside the cluster.

.DESCRIPTION
    Steps:
      1. Check docker and kubectl are available.
      2. Create a kind cluster named "nebula" if it does not exist yet.
      3. Build ghcr.io/amruthjakku/nebula:kind from docker/Dockerfile.
      4. Load the image into kind (kind load docker-image).
      5. helm upgrade --install nebula ./helm (ingress disabled, tag=kind).
      6. Wait for the rollout, then run a curl smoke loop from a throwaway
         pod inside the cluster against the Service (nebula:80/predict).

    Port-forward quirk: a kind node's ClusterIP / Service port is NOT
    reachable from the host directly, and there is no LoadBalancer IP.
    That is why the smoke test runs from inside the cluster (kubectl run
    pod -> http://nebula:80/predict). From the host you can instead run:
        kubectl port-forward svc/nebula -n nebula 8080:80
    and then curl http://localhost:8080/predict locally.

    This script deliberately does NOT delete the cluster at the end.
    Cleanup commands are printed at the end for you to run manually.

    Tools: kind.exe / helm.exe are taken from .tools\ when present,
    otherwise the plain names are resolved from PATH.
#>
[CmdletBinding()]
param(
    [int]$SmokeRequests = 100
)

$ErrorActionPreference = "Stop"

$RepoRoot  = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Cluster   = "nebula"
$Namespace = "nebula"
$ImageRepo = "ghcr.io/amruthjakku/nebula"
$ImageTag  = "kind"
$Image     = "${ImageRepo}:${ImageTag}"
$SmokePod  = "nebula-curl-smoke"

Set-Location $RepoRoot

function Resolve-Tool {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string]$BundledPath
    )
    if (Test-Path $BundledPath) {
        return (Resolve-Path $BundledPath).Path
    }
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($null -ne $cmd) {
        return $cmd.Source
    }
    throw "Required tool '$Name' not found (looked for $BundledPath and PATH). Install it or drop the .exe into .tools\."
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Exe,
        [Parameter(Mandatory = $true)][string[]]$CmdArgs
    )
    Write-Host "+ $Exe $($CmdArgs -join ' ')"
    & $Exe @CmdArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE : $Exe $($CmdArgs -join ' ')"
    }
}

# --- 1. Tool checks ---------------------------------------------------------
$KindExe    = Resolve-Tool -Name "kind"    -BundledPath (Join-Path $RepoRoot ".tools\kind.exe")
$HelmExe    = Resolve-Tool -Name "helm"    -BundledPath (Join-Path $RepoRoot ".tools\helm.exe")
$DockerExe  = Resolve-Tool -Name "docker"  -BundledPath (Join-Path $RepoRoot ".tools\docker.exe")
$KubectlExe = Resolve-Tool -Name "kubectl" -BundledPath (Join-Path $RepoRoot ".tools\kubectl.exe")

Write-Host "kind:    $KindExe"
Write-Host "helm:    $HelmExe"
Write-Host "docker:  $DockerExe"
Write-Host "kubectl: $KubectlExe"

Invoke-Checked $DockerExe @("version")
Invoke-Checked $KubectlExe @("version", "--client")

# --- 2. Create the kind cluster if absent -----------------------------------
$existing = & $KindExe get clusters 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "kind get clusters failed - is Docker running?"
}
if (($existing | ForEach-Object { $_.Trim() }) -contains $Cluster) {
    Write-Host "kind cluster '$Cluster' already exists, reusing it."
} else {
    Write-Host "Creating kind cluster '$Cluster'..."
    Invoke-Checked $KindExe @("create", "cluster", "--name", $Cluster)
}
Invoke-Checked $KubectlExe @("config", "use-context", "kind-$Cluster")

# --- 3. Build + load the image ----------------------------------------------
# Build context must be the repo root: docker/Dockerfile COPYs app/, model/, data/.
Invoke-Checked $DockerExe @("build", "-f", "docker/Dockerfile", "-t", $Image, ".")
Invoke-Checked $KindExe @("load", "docker-image", $Image, "--name", $Cluster)

# --- 4. Deploy with Helm -----------------------------------------------------
# ingress.enabled=false: kind has no ingress controller by default.
# image.pullPolicy=IfNotPresent: use the image just loaded into kind instead
# of trying to pull the :kind tag from the registry.
Invoke-Checked $HelmExe @(
    "upgrade", "--install", "nebula", "./helm",
    "-n", $Namespace, "--create-namespace",
    "--set", "image.repository=$ImageRepo",
    "--set", "image.tag=$ImageTag",
    "--set", "image.pullPolicy=IfNotPresent",
    "--set", "ingress.enabled=false"
)

# --- 5. Wait for rollout ------------------------------------------------------
Invoke-Checked $KubectlExe @("rollout", "status", "deployment/nebula", "-n", $Namespace, "--timeout=300s")
Invoke-Checked $KubectlExe @("get", "pods,svc", "-n", $Namespace)

# --- 6. Smoke test from inside the cluster -----------------------------------
# Runs a throwaway curl pod that hits the ClusterIP Service directly
# (nebula:80, i.e. Service port 80 -> container 8000). This avoids the
# host-reachability quirk described in the header.
# Note: pulling curlimages/curl needs network access from the kind node;
# offline, exec a python urllib loop from an app pod instead.
$payload = '{\"features\":[0.4416,0.4331,0.4114,0.3234]}'
$smokeScript = 'for i in $(seq 1 ' + $SmokeRequests + '); do ' +
    'curl -sS -f -X POST -H "Content-Type: application/json" ' +
    '-d "' + $payload + '" http://nebula:80/predict; echo; done; echo SMOKE_LOOP_DONE'

& $KubectlExe delete pod $SmokePod -n $Namespace --ignore-not-found --wait=false | Out-Null

Invoke-Checked $KubectlExe @(
    "run", $SmokePod, "-n", $Namespace,
    "--image=curlimages/curl:latest",
    "--restart=Never",
    "--command", "--", "sh", "-c", $smokeScript
)
Invoke-Checked $KubectlExe @("wait", "--for=condition=Ready", "pod/$SmokePod", "-n", $Namespace, "--timeout=180s")
& $KubectlExe logs -f $SmokePod -n $Namespace
if ($LASTEXITCODE -ne 0) {
    throw "Smoke pod logs failed with exit code $LASTEXITCODE"
}
& $KubectlExe delete pod $SmokePod -n $Namespace --ignore-not-found | Out-Null

# --- 7. Next steps (nothing is deleted automatically) -------------------------
Write-Host ""
Write-Host "Demo deployed. Useful commands:"
Write-Host "  kubectl get pods -n $Namespace -w"
Write-Host "  kubectl port-forward svc/nebula -n $Namespace 8080:80"
Write-Host '    then: curl -X POST http://localhost:8080/predict -H "Content-Type: application/json" -d ''{"features":[0.4416,0.4331,0.4114,0.3234]}'''
Write-Host ""
Write-Host "Cleanup (run manually when done):"
Write-Host "  $HelmExe uninstall nebula -n $Namespace"
Write-Host "  $KindExe delete cluster --name $Cluster"
