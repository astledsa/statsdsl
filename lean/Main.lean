import Model

open Lean

namespace StatDSL

structure Diagnostic where
  message : String
  owner : Option Meta := none
  deriving Inhabited

abbrev Check := Except Diagnostic

def reject (m : Meta) (message : String) : Check α := .error ⟨message, some m⟩

def decode (owner : Option Meta) (value : Except String α) : Check α :=
  value.mapError fun message => ⟨message, owner⟩

def fields (j : Json) (m : Meta) (keys : List String) : Check Unit := do
  let obj ← decode (some m) j.getObj?
  for (key, _) in obj.toList do
    unless ("node_id" :: "span" :: keys).contains key do reject m s!"Unexpected field '{key}'"

def readMeta (j : Json) : Check Meta := do
  let m : Meta ← decode none (fromJson? j)
  if m.node_id.isEmpty || m.span.start >= m.span.end then reject m "Invalid node metadata"
  return m

def field (j : Json) (m : Meta) (key : String) : Check Json :=
  decode (some m) (j.getObjVal? key)

def readField [FromJson α] (j : Json) (m : Meta) (key : String) : Check α := do
  decode (some m) (fromJson? (← field j m key))

def identifier (s : String) : Bool :=
  let alpha := fun c : Char => ('a' ≤ c && c ≤ 'z') || ('A' ≤ c && c ≤ 'Z') || c == '_'
  match s.toList with
  | [] => false
  | c :: cs => alpha c && cs.all (fun x => alpha x || x.isDigit)

def readName (j : Json) (m : Meta) : Check String := do
  let n : String ← readField j m "name"
  unless identifier n do reject m "Invalid identifier"
  return n

namespace Raw

def space (j : Json) : Check SpaceSpec := do
  let m ← readMeta j
  let k : String ← readField j m "kind"
  match k with
  | "Real" | "PosReal" =>
    fields j m ["kind"]
    return ⟨m, k, none⟩
  | "Vector" | "PSDMatrix" =>
    fields j m ["kind", "dimension"]
    let d ← field j m "dimension"
    match d.getNat?, d.getStr? with
    | .ok n, _ =>
      if n == 0 then reject m "Dimension must be positive" else return ⟨m, k, some (.inl n)⟩
    | _, .ok s =>
      if identifier s then return ⟨m, k, some (.inr s)⟩ else reject m "Invalid dimension name"
    | _, _ => reject m "Expected a positive integer or symbolic dimension"
  | _ => reject m s!"Unsupported space '{k}'"

def reference (j : Json) (kind : String) : Check (Meta × String) := do
  let m ← readMeta j
  fields j m ["kind", "name"]
  unless (← readField j m "kind") == kind do reject m s!"Expected {kind}"
  return (m, ← readName j m)

def literal (m : Meta) (j : Json) : Check Literal := do
  if let .ok n := j.getNum? then return .scalar n
  let xs ← decode (some m) j.getArr?
  if xs.isEmpty then reject m "Empty tensor literal"
  if let .ok ns := xs.mapM Json.getNum? then return .vector ns
  let rows ← decode (some m) (xs.mapM fun row => do (← row.getArr?).mapM Json.getNum?)
  let width := rows[0]!.size
  if width == 0 || !(rows.all fun row => row.size == width) then reject m "Expected a rectangular nonempty matrix"
  return .matrix rows

def expr (j : Json) : Check Expr := do
  let m ← readMeta j
  match (← readField j m "kind" : String) with
  | "Literal" =>
    fields j m ["kind", "value"]
    return .literal m (← literal m (← field j m "value"))
  | "ValueId" =>
    let (_, n) ← reference j "ValueId"
    return .ref m n
  | k => reject m s!"Unsupported expression '{k}'"

def map (j : Json) : Check Map := do
  let m ← readMeta j
  match (← readField j m "kind" : String) with
  | "Linear" =>
    fields j m ["kind", "weights"]
    return .linear m (← expr (← field j m "weights"))
  | "RandomWalk" =>
    fields j m ["kind"]
    return .randomWalk m
  | k => reject m s!"Unsupported map '{k}'"

partial def kernel (j : Json) : Check Kernel := do
  let m ← readMeta j
  match (← readField j m "kind" : String) with
  | "Lift" =>
    fields j m ["kind", "map"]
    return .lift m (← map (← field j m "map"))
  | "Gaussian" =>
    fields j m ["kind", "loc", "scale"]
    return .gaussian m (← expr (← field j m "loc")) (← expr (← field j m "scale"))
  | "MVNormal" =>
    fields j m ["kind", "loc", "covariance"]
    return .mvnormal m (← expr (← field j m "loc")) (← expr (← field j m "covariance"))
  | "seq" =>
    fields j m ["kind", "left", "right"]
    return .seq m (← kernel (← field j m "left")) (← kernel (← field j m "right"))
  | "scan" =>
    fields j m ["kind", "step"]
    return .scan m (← kernel (← field j m "step"))
  | "KernelId" =>
    let (_, n) ← reference j "KernelId"
    return .ref m n
  | k => reject m s!"Unsupported kernel '{k}'"

def inference (j : Json) : Check Inference := do
  let m ← readMeta j
  fields j m ["kind", "model", "observation"]
  unless (← readField j m "kind" : String) == "filter" do reject m "Expected filter"
  let obs ← field j m "observation"
  let om ← readMeta obs
  fields obs om ["kind", "stream"]
  unless (← readField obs om "kind" : String) == "observe" do reject om "Expected observe"
  let (sm, sn) ← reference (← field obs om "stream") "ObservationId"
  return ⟨m, ← kernel (← field j m "model"), om, sm, sn⟩

def decision (j : Json) : Check Decision := do
  let m ← readMeta j
  fields j m ["kind", "belief", "action", "utility"]
  unless (← readField j m "kind" : String) == "decide" do reject m "Expected decide"
  let (bm, bn) ← reference (← field j m "belief") "BeliefId"
  let (um, un) ← reference (← field j m "utility") "UtilityId"
  return ⟨m, bm, bn, ← space (← field j m "action"), um, un⟩

def symbol (j : Json) : Check Symbol := do
  let m ← readMeta j
  fields j m ["name", "role", "space"]
  let role : String ← readField j m "role"
  unless ["param", "obs", "latent"].contains role do reject m "Invalid symbol role"
  return ⟨m, ← readName j m, role, ← space (← field j m "space")⟩

def decl (parse : Json → Check α) (j : Json) : Check (Decl α) := do
  let m ← readMeta j
  fields j m ["name", "value"]
  return ⟨m, ← readName j m, ← parse (← field j m "value")⟩

def Program.fromJson (j : Json) : Check Program := do
  let m ← readMeta j
  fields j m ["kind", "symbols", "forward", "inference", "decision"]
  unless (← readField j m "kind" : String) == "Program" do reject m "Expected Program"
  let block := fun key => do decode (some m) (← field j m key).getArr?
  return ⟨m, ← (← block "symbols").mapM symbol,
    ← (← block "forward").mapM (decl kernel),
    ← (← block "inference").mapM (decl Raw.inference),
    ← (← block "decision").mapM (decl Raw.decision)⟩

end Raw

structure Resolved where
  m : Meta
  space : Space

def resolve (dims : Json) (spec : Raw.SpaceSpec) : Check Resolved := do
  let s ← match spec.kind, spec.dimension with
    | "Real", _ => pure Space.real
    | "PosReal", _ => pure Space.positive
    | kind, some dim => do
      let n ← match dim with
        | .inl n => pure n
        | .inr name => match (dims.getObjVal? name).bind Json.getNat? with
          | .ok n => pure n
          | .error _ => reject spec.m s!"Missing positive dimension '{name}' in dimensions JSON"
      if n == 0 then reject spec.m "Dimension must be positive"
      pure (if kind == "Vector" then Space.vector n else Space.psd n)
    | _, none => reject spec.m "Missing dimension"
  return ⟨spec.m, s⟩

structure Context where
  symbols : Array (Raw.Symbol × Resolved)
  forward : Array (Raw.Decl Raw.Kernel)

def lookupSymbol (ctx : Context) (m : Meta) (name : String) : Check (Raw.Symbol × Resolved) :=
  match ctx.symbols.find? (fun (s, _) => s.name == name) with
  | some s => pure s
  | none => reject m s!"Unknown symbol '{name}'"

inductive Shape where
  | scalar (positive : Bool)
  | vector (n : Nat)
  | matrix (rows cols : Nat) (knownPSD : Bool)
  deriving Inhabited

def shape (ctx : Context) (e : Raw.Expr) : Check Shape := do
  match e with
  | .ref m name =>
    let (s, r) ← lookupSymbol ctx m name
    if s.role == "latent" then reject m "A Phase 1 slot cannot read a latent directly; use the incoming state port"
    return match r.space with
      | .real => .scalar false
      | .positive => .scalar true
      | .vector n => .vector n
      | .psd n => .matrix n n true
  | .literal _ (.scalar n) => return .scalar (n.mantissa > 0)
  | .literal _ (.vector xs) => return .vector xs.size
  | .literal _ (.matrix xs) =>
    let width := xs[0]!.size
    -- Accept diagonal PSD literals without relying on floating-point eigenvalue tests.
    let psd := xs.size == width && xs.toList.zipIdx.all fun (row, i) =>
      row.toList.zipIdx.all fun (x, j) => if i == j then x.mantissa ≥ 0 else x.mantissa == 0
    return .matrix xs.size width psd

structure Checked (i : Space) where
  out : Space
  kernel : Kernel i out
  order : List String


def forwardRef (ctx : Context) (stack : List String) (m : Meta) (name : String) : Check (Raw.Decl Raw.Kernel) := do
  if stack.contains name then reject m s!"Cyclic forward reference '{name}'"
  match ctx.forward.find? (fun d => d.name == name) with
  | some d => pure d
  | none => reject m s!"Unknown forward kernel '{name}'"

partial def checkKernel (ctx : Context) (stack : List String) (input : Space)
    (term : Raw.Kernel) : Check (Checked input) := do
  match term with
  | .ref m name =>
    let d ← forwardRef ctx stack m name
    let k ← checkKernel ctx (name :: stack) input d.value
    return { k with order := k.order ++ [d.m.node_id, m.node_id] }
  | .seq m l r =>
    let x ← checkKernel ctx stack input l
    let y ← checkKernel ctx stack x.out r
    return ⟨y.out, .seq x.kernel y.kernel, x.order ++ y.order ++ [m.node_id]⟩
  | .scan m _ => reject m "A scan is only allowed at the filter boundary"
  | .lift m (.randomWalk w) => return ⟨input, .lift .identity, [w.node_id, m.node_id]⟩
  | .lift m (.linear w weights) =>
    let ws ← shape ctx weights
    let order := [weights.owner.node_id, w.node_id, m.node_id]
    let result : Check (Checked input) :=
      match (motive := (s : Space) → Shape → Check (Checked s)) input, ws with
      | .real, .scalar _ => pure ⟨.real, .lift (.scalar weights), order⟩
      | .vector n, .vector k => do
        if n != k then reject w "Linear weight vector does not match input dimension"
        return ⟨.real, .lift (.dot weights), order⟩
      | .vector n, .matrix rows cols _ => do
        if n != cols then reject w "Linear matrix columns do not match input dimension"
        return ⟨.vector rows, .lift (.matrix weights), order⟩
      | _, _ => reject w "Linear weights do not match the input space"
    result
  | .gaussian m loc scale =>
    let result : Check (Checked input) :=
      match (motive := (s : Space) → Check (Checked s)) input with
      | .real => do
        let .scalar _ ← shape ctx loc | reject loc.owner "Gaussian location must be scalar"
        let .scalar true ← shape ctx scale | reject scale.owner "Gaussian scale must be a positive literal or a PosReal symbol"
        return ⟨.real, .gaussian loc scale, [loc.owner.node_id, scale.owner.node_id, m.node_id]⟩
      | _ => reject m "Gaussian requires a Real input"
    result
  | .mvnormal m loc covariance =>
    let result : Check (Checked input) :=
      match (motive := (s : Space) → Check (Checked s)) input with
      | .vector n => do
        let locShape ← shape ctx loc
        let validLoc := match loc, locShape with
          | _, .vector k => k == n
          | .literal _ (.scalar x), _ => x.mantissa == 0
          | _, _ => false
        unless validLoc do reject loc.owner "MVNormal location must match the input vector (or be literal zero)"
        let .matrix rows cols true ← shape ctx covariance |
          reject covariance.owner "MVNormal covariance must be a PSDMatrix symbol or a diagonal PSD literal"
        if rows != n || cols != n then reject covariance.owner "MVNormal covariance does not match input dimension"
        return ⟨.vector n, .mvnormal loc covariance, [loc.owner.node_id, covariance.owner.node_id, m.node_id]⟩
      | _ => reject m "MVNormal requires a Vector input"
    result

partial def deref (ctx : Context) (stack : List String) (term : Raw.Kernel) :
    Check (Raw.Kernel × List String × List String) := do
  match term with
  | .ref m name =>
    let d ← forwardRef ctx stack m name
    let (k, seen, order) ← deref ctx (name :: stack) d.value
    return (k, seen, order ++ [d.m.node_id, m.node_id])
  | k => return (k, stack, [])

def checkFilter (ctx : Context) (state : Space) (f : Raw.Inference) : Check (Belief state × List String) := do
  let (obs, os) ← lookupSymbol ctx f.stream f.streamName
  unless obs.role == "obs" do reject f.stream "Expected an obs stream"
  let (scan, visited, scanOrder) ← deref ctx [] f.model
  let .scan sm step := scan | reject f.m "Phase 1 filter requires scan(step)"
  let (body, visited, stepOrder) ← deref ctx visited step
  let .seq bm transition emission := body | reject sm "scan step must be seq(transition, emission)"
  let t ← checkKernel ctx visited state transition
  if ht : t.out = state then
    let e ← checkKernel ctx visited state emission
    unless e.out == os.space do reject f.stream "Emission output does not match the observed stream space"
    return (⟨e.out, cast (congrArg (Kernel state) ht) t.kernel, e.kernel⟩,
      t.order ++ e.order ++ [bm.node_id] ++ stepOrder ++ [sm.node_id] ++ scanOrder ++
      [f.stream.node_id, f.observe.node_id, f.m.node_id])
  else reject bm "Scan transition must preserve the latent state space"

partial def validateNodes (j : Json) (ids : Std.HashSet String) : Check (Std.HashSet String) := do
  match j with
  | .obj obj =>
    let mut seen := ids
    if (j.getObjVal? "node_id").isOk then
      let m ← readMeta j
      if seen.contains m.node_id then reject m "Duplicate node_id"
      seen := seen.insert m.node_id
    for (_, child) in obj.toList do seen ← validateNodes child seen
    return seen
  | .arr arr => arr.foldlM (fun acc child => validateNodes child acc) ids
  | _ => pure ids

def spaceJson (r : Resolved) : Json :=
  let (kind, extra) := match r.space with
    | .real => ("Real", [])
    | .positive => ("PosReal", [])
    | .vector n => ("Vector", [("dimension", toJson n)])
    | .psd n => ("PSDMatrix", [("dimension", toJson n)])
  Json.mkObj ([("node_id", toJson r.m.node_id), ("span", toJson r.m.span), ("kind", toJson kind)] ++ extra)

def bijector (s : Space) : String := match s with
  | .positive => "positive"
  | .psd _ => "psd"
  | _ => "identity"

def certify (raw dims : Json) : Check Json := do
  let p ← Raw.Program.fromJson raw
  let _ ← validateNodes raw {}
  let mut names : Std.HashSet String := {}
  let mut order := []
  let declarations := p.symbols.toList.map (fun s => (s.m, s.name)) ++
    p.forward.toList.map (fun d => (d.m, d.name)) ++ p.inference.toList.map (fun d => (d.m, d.name)) ++
    p.decision.toList.map (fun d => (d.m, d.name))
  for (m, name) in declarations do
    if names.contains name then reject m s!"Duplicate declaration '{name}'"
    names := names.insert name
  let symbols ← p.symbols.mapM fun s => do return (s, ← resolve dims s.space)
  let ctx : Context := ⟨symbols, p.forward⟩
  let #[(_, state)] := symbols.filter (fun (s, _) => s.role == "latent") |
    reject p.m "Phase 1 requires exactly one latent state declaration"
  unless (match state.space with | .real | .vector _ => true | _ => false) do
    reject state.m "Latent state must be Real or Vector"
  if p.inference.isEmpty then reject p.m "Phase 1 requires at least one filter"
  let mut resolved := symbols.toList.map Prod.snd
  for (s, r) in symbols do order := order ++ [r.m.node_id, s.m.node_id]
  let mut beliefs : Array (String × Belief state.space) := #[]
  for d in p.inference do
    let (b, ids) ← checkFilter ctx state.space d.value
    beliefs := beliefs.push (d.name, b)
    order := order ++ ids ++ [d.m.node_id]
  for d in p.forward do
    unless order.contains d.m.node_id do reject d.m "Forward declaration is not reachable from a filter"
  for d in p.decision do
    let v := d.value
    let some (_, b) := beliefs.find? (fun (name, _) => name == v.beliefName) |
      reject v.belief "Decision must reference an inferred belief"
    let a ← resolve dims v.action
    let _decision : Decision a.space := ⟨state.space, b, v.utilityName⟩
    order := order ++ [v.belief.node_id, a.m.node_id, v.utility.node_id, v.m.node_id, d.m.node_id]
    resolved := resolved ++ [a]
  let obj ← decode (some p.m) raw.getObj?
  let extra := [
    ("resolvedSpaces", Json.mkObj (resolved.map fun r => (r.m.node_id, spaceJson r))),
    ("bijectors", Json.mkObj (resolved.map fun r => (r.m.node_id, toJson (bijector r.space)))),
    ("rung", toJson (1 : Nat)), ("target", toJson "JAX/Dynamax"),
    ("topoOrder", toJson (order ++ [p.m.node_id]).eraseDups), ("warnings", Json.arr #[])]
  return Json.mkObj (obj.toList ++ extra)

end StatDSL

def main (args : List String) : IO UInt32 := do
  let stdout ← IO.getStdout
  let stderr ← IO.getStderr
  let result ← try
    match args with
    | [] | [_] =>
      let dims ← match args with
        | [path] => IO.FS.readFile path
        | _ => pure "{}"
      let source ← (← IO.getStdin).readToEnd
      pure (do
        let config ← StatDSL.decode none (Json.parse dims)
        let _ ← StatDSL.decode none config.getObj?
        StatDSL.certify (← StatDSL.decode none (Json.parse source)) config)
    | _ => pure (.error ⟨"Usage: statdsl [dimensions.json] < raw.json", none⟩)
  catch e => pure (.error ⟨toString e, none⟩)
  match result with
  | .ok cir => stdout.putStrLn cir.compress; return 0
  | .error d =>
    let location := match d.owner with
      | some m => [("node_id", toJson m.node_id), ("span", toJson m.span)]
      | none => []
    stderr.putStrLn (Json.mkObj [("diagnostics", Json.arr #[Json.mkObj (("message", toJson d.message) :: location)])]).compress
    return 1
