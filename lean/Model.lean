import Lean

open Lean

namespace StatDSL

structure Span where
  start : Nat
  «end» : Nat
  deriving FromJson, ToJson, Inhabited

structure Meta where
  node_id : String
  span : Span
  deriving FromJson, ToJson, Inhabited

/- Raw syntax and its shape-indexed, linear-Gaussian model. -/

inductive Space where
  | real | positive | vector (n : Nat) | psd (n : Nat)
  deriving DecidableEq, Inhabited

namespace Raw

structure SpaceSpec where
  m : Meta
  kind : String
  dimension : Option (Nat ⊕ String)
  deriving Inhabited

inductive Literal where
  | scalar (x : JsonNumber)
  | vector (xs : Array JsonNumber)
  | matrix (xs : Array (Array JsonNumber))
  deriving Inhabited

inductive Expr where
  | literal (m : Meta) (value : Literal)
  | ref (m : Meta) (name : String)
  deriving Inhabited

def Expr.owner : Expr → Meta
  | .literal m _ | .ref m _ => m

inductive Map where
  | linear (m : Meta) (weights : Expr)
  | randomWalk (m : Meta)
  deriving Inhabited

inductive Kernel where
  | lift (m : Meta) (map : Map)
  | gaussian (m : Meta) (loc scale : Expr)
  | mvnormal (m : Meta) (loc covariance : Expr)
  | seq (m : Meta) (left right : Kernel)
  | scan (m : Meta) (step : Kernel)
  | ref (m : Meta) (name : String)
  deriving Inhabited

structure Symbol where
  m : Meta
  name : String
  role : String
  space : SpaceSpec

structure Decl (α : Type) where
  m : Meta
  name : String
  value : α

structure Inference where
  m : Meta
  model : Kernel
  observe : Meta
  stream : Meta
  streamName : String

structure Decision where
  m : Meta
  belief : Meta
  beliefName : String
  action : SpaceSpec
  utility : Meta
  utilityName : String

structure Program where
  m : Meta
  symbols : Array Symbol
  forward : Array (Decl Kernel)
  inference : Array (Decl Inference)
  decision : Array (Decl Decision)

end Raw
inductive Map : Space → Space → Type where
  | identity : Map s s
  | scalar (weights : Raw.Expr) : Map .real .real
  | dot (weights : Raw.Expr) : Map (.vector n) .real
  | matrix (weights : Raw.Expr) : Map (.vector n) (.vector m)

inductive Kernel : Space → Space → Type where
  | lift : Map i o → Kernel i o
  | gaussian (loc scale : Raw.Expr) : Kernel .real .real
  | mvnormal (loc covariance : Raw.Expr) : Kernel (.vector n) (.vector n)
  | seq : Kernel i m → Kernel m o → Kernel i o

structure Belief (s : Space) where
  observed : Space
  transition : Kernel s s
  emission : Kernel s observed

structure Decision (a : Space) where
  state : Space
  belief : Belief state
  utility : String

end StatDSL
