import Lean

open Lean

private def read [FromJson α] (j : Json) (key : String) : Except String α := do
  fromJson? (← j.getObjVal? key)

private def reference (j : Json) (allowJoin : Bool) : Except String Nat := do
  let view : String ← read j "view"
  if view.isEmpty then throw "Expected a view reference"
  let _buffer : Nat ← read j "buffer"
  if let .ok anchorJoin := j.getObjVal? "asof_join" then
    unless allowJoin do throw "asof_join is only allowed in a causal source"
    let anchor : String ← read anchorJoin "anchor"
    if anchor.isEmpty then throw "Expected an asof_join anchor view"
  read j "offset"

private def verify (j : Json) : Except String Json := do
  let grid ← j.getObjVal? "grid"
  let _start : Int ← read grid "start"
  let step : Nat ← read grid "step"
  let count : Nat ← read grid "count"
  let size : Nat ← read j "blockSize"
  unless step > 0 && size >= 4 && size <= 256 && count >= size && count <= 4096 && count % size == 0 do
    throw "Expected a positive TimeGrid with complete blocks"
  let source ← reference (← j.getObjVal? "source") true
  unless source % step == 0 do throw "Source lag must align with TimeGrid"
  unless (← read j "account") == "global_ledger" do throw "Query must use the global ledger"
  let tier : Nat ← match (← read j "null"), (← read j "statistic"), (← read j "calibration"), (← read j "assumption") with
    | "Independent", "Pearson", "CircularShift", "ConditionalCyclicInvariance"
    | "Independent", "HSIC", "CircularShift", "ConditionalCyclicInvariance" => do
      let target ← reference (← j.getObjVal? "target") false
      unless target % step == 0 do throw "Target lead must align with TimeGrid"
      pure 2
    | "Gaussian", "ScaleLR", "Analytic", "ConditionalStandardNormal" =>
      if (j.getObjVal? "target").isOk then throw "Gaussian scale test has no target" else pure 1
    | "Gaussian", "GaussianSplitLR", "Analytic", "ConditionalIIDGaussian" => do
      if (j.getObjVal? "target").isOk then throw "Gaussian split test has no target"
      if size < 8 then throw "Gaussian split test requires at least eight rows per block"
      pure 1
    | _, _, _, _ => throw "Incompatible null, discrepancy, calibration, or invariance assumption"
  return Json.mkObj [("query", j), ("tier", toJson tier)]

def main : IO UInt32 := do
  let input ← (← IO.getStdin).readToEnd
  match Json.parse input >>= verify with
  | .ok result => (← IO.getStdout).putStrLn result.compress; return 0
  | .error message =>
    let owner := (Json.parse input >>= fun j => j.getObjVal? "node_id").toOption.getD Json.null
    (← IO.getStderr).putStrLn (Json.mkObj [("node_id", owner), ("message", toJson message)]).compress
    return 1
