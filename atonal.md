> built 2026-12-23 21:11 UTC from 0d26fb2 (main) · atonal 0.0.9. Details: build_info.json

# index.html.md

# atonal

Tools for mathematical analysis of 12‑tone musical structures.

## 1) Context and goals

This package focuses on **pitch‑class set theory** (Forte-style set classes and
related relationships) as a practical, data-oriented toolkit.

The core abstraction is a **pitch class**: pitches modulo 12, typically labeled
`0..11` (0=C, 1=C♯, …, 11=B). A **pitch‑class set** (pc‑set) is an **unordered**
collection of pitch classes, ignoring octave and enharmonic spelling.

This is the same abstraction pipeline described in
[A mathematics of musical harmony](https://github.com/thorwhalen/atonal/blob/main/misc/docs/A%20mathematics%20of%20musical%20harmony.md):

- move from sound → pitch,
- discretize to 12‑TET,
- quotient by octave/enharmonic equivalence,
- study **subsets** of the 12 pitch classes,
- and then factor by musically meaningful symmetries (especially
  **transposition** $T_n$ and **inversion** $I$).

Under $T/I$ equivalence, many different pc‑sets collapse into a single set class
represented by a canonical **prime form**. That enables combinatorial analysis
of harmonic “shapes” independent of key.

`atonal` aims to make these objects and relations easy to compute, and (crucially)
easy to *analyze as data*.

## 2) Data in `misc/tables`

![Mathematical Analysis tools for 12-tone musical structures](https://github.com/user-attachments/assets/e6c82388-d402-4f19-9add-4bdd54e9f544)

The folder `misc/tables/` contains precomputed tables (Parquet format) that
represent:

- **Nodes**: every subset of the 12 pitch classes ($2^{12} = 4096$ rows)
- **Links**: several useful relations between those subsets (edge tables)

These tables are generated in `misc/making_pitch_class_sets_data.ipynb` using functions from
`atonal/base.py`.

### 2.1 Nodes table: `pitch_class_sets/pitch_class_sets.parquet`

This file contains 4096 rows, one for each pitch‑class subset.

You can load it with pandas:

```python
import pandas as pd

nodes = pd.read_parquet("misc/tables/pitch_class_sets/pitch_class_sets.parquet")
```

Field guide:

- `id_` (int, 0..4095)
  - A 12‑bit bitmap encoding the set: bit `i` is 1 iff pitch class `i` is present.
  - This is a compact single‑identifier for joins across all link tables.
- `pcset` (sequence of ints)
  - The sorted pitch classes present in the set.
  - Example: `(0, 4, 7)` is the C major triad pc‑set.
- `cardinality` (int)
  - The number of pitch classes in the set (size of `pcset`).
- `contains_zero` (bool)
  - Convenience feature: whether pitch class 0 is present.
  - Useful because many canonical representatives are transposed to include 0.
- `complement_id` (int)
  - Bitmap id of the complement set with respect to the 12‑tone universe.
  - Computed as `4095 ^ id_`.
- `prime_form` (sequence of ints)
  - Canonical representative of the set class under $T/I$ equivalence.
  - Computed by comparing best normal order of the set and its inversion,
    transposed to start at 0, then choosing the lexicographically smallest.
  - Example: major/minor triads share prime form `[0, 3, 7]`.
- `forte_name` (str or null)
  - Forte set‑class label for cardinalities 3..9 when defined (e.g. `"3-11"`,
    `"6-Z29"`).
  - For 7..9 the name is derived via complement labeling (same suffix).
  - Null outside 3..9.
- `is_forte_set` (bool)
  - True when the row’s `pcset` is itself a canonical prime‑form representative
    for a Forte-labeled class (i.e. `pcset == prime_form` and that prime form
    is in the module’s Forte lookup table).
  - Practically: “one chosen representative per set class” (where available).
- `interval_vector` (length‑6 sequence of ints)
  - The interval‑class vector $(ic_1, ic_2, ic_3, ic_4, ic_5, ic_6)$.
  - Each entry counts unordered pitch‑class pairs at that interval class,
    where interval class is the shortest distance mod 12.
  - This is a key invariant for characterizing harmonic color.
- `is_t_symmetric` (bool)
  - True if the set is invariant under some non‑zero transposition $T_n$.
  - Symmetric sets have fewer than 12 distinct transpositions.
- `z_correspondent_prime_form` (sequence of ints or null)
  - Prime form of the Z‑correspondent, if any.
  - Z‑related sets share the same `interval_vector` but are not $T/I$ equivalent.
  - Reported only when a correspondent exists in the module’s Forte catalog.
- `z_correspondent_forte_name` (str or null)
  - Forte label for the Z‑correspondent (when available).
- `n_T` (int)
  - Number of distinct transpositions in the set’s $T$ orbit.
  - For symmetric sets this is less than 12.
- `n_I` (int)
  - Number of distinct inversions in the set’s $I T$ orbit.
- `kh_size` (int)
  - Size of the set’s Forte **$K_h$ subcomplex** under the operational
    definition used in `atonal.base.kh_complex_size()`.
  - Intuition: counts how many sets are linked to the nexus set by reciprocal
    inclusion relations involving both the set and its complement.
- `hexachord_combinatorial` (str or null)
  - Combinatoriality label for hexachords (cardinality 6):
    - `"a"`: all‑combinatorial (both T and I combinatorial)
    - `"p"`: prime combinatorial (T combinatorial only)
    - `"i"`: inversion combinatorial (I combinatorial only)
  - Null for non‑hexachords.
- `max_T_invariance` (int) and `max_T_invariance_n` (int)
  - Over all non‑trivial transpositions $T_n$ (n=1..11),
    `max_T_invariance` is the maximum number of pitch classes left invariant
    under the best such $T_n$; `_n` stores the argmax.
- `max_I_invariance` (int) and `max_I_invariance_n` (int)
  - Analogous invariance count for inversion‑transpositions $I T_n$ (n=0..11).
- `best_normal_order` (sequence of ints)
  - Forte “packed” normal order: a most‑compact cyclic ordering of the set.
  - This is the canonical pre‑prime template used before transposing to 0.
- `label` (str)
  - A human-friendly label for plotting/inspection.
  - Typically includes `forte_name` when present and the concrete `pcset`.

### 2.2 Links tables: `misc/tables/pitch_class_sets/links/*.parquet`

These Parquet files are edge tables that relate nodes by `id_`.

Load example:

```python
import pandas as pd

nodes = pd.read_parquet("misc/tables/pitch_class_sets/pitch_class_sets.parquet")
links = pd.read_parquet(
    "misc/tables/pitch_class_sets/links/immediate_subset_links.parquet"
)

edges = links.merge(
    nodes.add_prefix("src_"), left_on="source", right_on="src_id_"
).merge(nodes.add_prefix("tgt_"), left_on="target", right_on="tgt_id_")
```

Link tables and meanings:

#### `complement_links.parquet`

- Columns: `source`, `target`
- Meaning: pairs each set with its 12‑tone complement.
- Construction: `target = 4095 ^ source`.
- Notes:
  - Stored once per undirected pair (2048 edges).

#### `immediate_subset_links.parquet`

- Columns: `source`, `target`
- Meaning: Hasse diagram edges of the subset lattice.
  - `target` is obtained by adding exactly one pitch class to `source`.
  - `cardinality(target) = cardinality(source) + 1`.
- Musical intuition: moving by one pitch class is the smallest possible change
  in “pitch material” at the pc‑set level.

#### `ti_equiv_links.parquet`

- Columns: `source`, `target`
- Meaning: connects pc‑sets that belong to the same $T/I$ set class
  (i.e. share `prime_form`).
- Notes:
  - This is an undirected, all‑pairs‑within‑class expansion.
  - Use it to move between different transpositions/inversions of the “same”
    harmonic shape.

#### `z_relation_links.parquet`

- Columns: `source`, `target`, `interval_vector`, `prime_form_a`, `prime_form_b`
- Meaning: connects sets that share the same `interval_vector` but have different
  `prime_form` (i.e. are not $T/I$ equivalent).
- Notes:
  - If you want the classical Forte Z‑relations, you will typically filter this
    table to cardinalities 3..9 and/or to rows where `forte_name` is non‑null.

#### `rp_triads.parquet` and `rp_tetrads.parquet`

- Columns: `source`, `target`, `max_common`
- Meaning: Forte **$R_p$ similarity** relation, computed within a fixed
  cardinality.
  - Two sets of size $n$ are $R_p$‑similar when, under some $T_n$ or $I T_n$,
    they share exactly $n-1$ pitch classes.
  - For `rp_triads`, `max_common` is 2.
  - For `rp_tetrads`, `max_common` is 3.
- Musical intuition: “closest neighbors” within a fixed chord size, allowing
  transposition/inversion.

## 3) Main functions used to build the data

The tables above are built in `misc/making_pitch_class_sets_data.ipynb` using these functions
from `atonal/base.py`:

- `build_pcset_nodes_df()`
  - Generates the 4096‑row nodes table, computing prime forms, interval vectors,
    invariances, $K_h$ sizes, and labels.
- `build_immediate_subset_links_df()`
  - Generates the subset lattice edges (add one pitch class).
- `build_complement_links_df()`
  - Generates complement pairs.
- `build_ti_equivalence_links_df(nodes_df)`
  - Connects sets with the same `prime_form` (same $T/I$ class).
- `build_z_relation_links_df(nodes_df)`
  - Connects sets with the same `interval_vector` but different `prime_form`.
- `build_rp_similarity_links_df(nodes_df, cardinality=3|4)`
  - Generates $R_p$ similarity graphs for triads/tetrads.

Core primitives used in these builders (also useful directly):

- `int_to_pcset()` / `pcset_to_int()` for conversion between bitmap ids and
  explicit pc‑sets.
- `prime_form()`, `best_normal_order()`, `interval_vector()`.
- `forte_name()` and `z_correspondent_prime_form()`.

---

### Development note

The precomputed tables in `misc/tables/` are meant to be usable as-is for
analysis and graph workflows; the builders are provided so you can regenerate
or extend the data with your own fields/relations.


# api.html.md

# API reference

| [`atonal`](_autosummary/atonal.html.md#module-atonal)   | atonal — utilities for atonal / pitch-class-set music theory.   |
|-------------------------------------------------------------------------|-----------------------------------------------------------------|


# _autosummary/atonal.html.md

# atonal

atonal — utilities for atonal / pitch-class-set music theory.

Prime forms, transposition/inversion equivalence, normal order, and related
set-theoretic operations on pitch-class sets. See [`atonal.base`](_autosummary/atonal.base.html.md#module-atonal.base) for the
core functions.

### Modules

| [`base`](_autosummary/atonal.base.html.md#module-atonal.base)   | base.py   |
|----------------------------------------------------------------------------|-----------|


# _autosummary/atonal.base.html.md

# atonal.base

base.py

A comprehensive module for pitch-class set theory and chord voicing analysis.

This module provides two main functionalities:

1. **Forte-Style Pitch-Class Set Theory** (Section 0)
   - Complete enumeration and analysis of all 4,096 subsets of the 12 pitch classes
   - Implementation of Allen Forte’s analytical framework from “The Structure of
   > Atonal Music” (1973)
   - Computation of prime forms, interval vectors, Z-relations, invariance properties,
     and more
   - See `tonal/misc/forte_sets.md` for comprehensive field documentation
2. **Chord Voicing Generation and Graph Construction** (Sections 1-4)
   - Enumeration of chord voicings in bounded pitch ranges
   - Graph construction based on voice-leading, shared pitch classes, and subset
   > relations
   - Flexible link types for different analytical purposes

## Conventions

- Pitch classes are 0..11 (0 = C, 1 = C#, …, 11 = B)
- Pitches (not just pitch classes) are integers too: 60 = C4, etc., but here we
  mostly use small integers as semitone offsets from a root
- A “pc-set” is a frozenset of pitch classes
- A “voicing” is a tuple of *pitches* (ordered), e.g. (0, 4, 7), (0, 7, 12)
- A “chord node” in the graph is usually an int-indexed entry referring to a
  voicing or a pc-set

## Differences from pctheory

This implementation differs from the `pctheory` library in several ways:

1. **Prime form algorithm**: Uses lexicographic normal order vs pctheory’s
   “weight from right” approach. Results match for 99%+ of sets but may differ
   for edge cases. Use `validate_prime_forms()` to check.
2. **Scope**: Focuses on mod-12 chromatic sets. pctheory supports arbitrary
   moduli (e.g., mod-24 for quarter-tones).
3. **Data structures**: Returns frozensets/tuples vs pctheory’s PitchClass objects.
4. **Output format**: Builds pandas DataFrames for graph analysis vs pctheory’s
   object-oriented SetClass API.
5. **Additional features**: This module includes:
   - `multiply()` for M_n transformations
   - `contains_abstract_subset()` for abstract inclusion checking
   - `get_k_complex_size()` for K complex calculations (non-reciprocal version)
   - Comprehensive DataFrame builders for network analysis
6. **Missing features**: Compared to pctheory, this module does not include:
   - Carter and Morris naming systems
   - Ordered operations (retrograde, rotate) for pc-segments
   - Microtonal support (mod 24+)
   - Full invariance vectors (8-element format)

## Validation

Run validation tests with:

```pycon
>>> from atonal.base import validate_prime_forms
>>> validate_prime_forms()
✓ All prime forms match Forte canonical forms!
```

### References

Forte, Allen. “The Structure of Atonal Music.” Yale University Press, 1973.
[https://www.amazon.com/Structure-Atonal-Music-Allen-Forte/dp/0300021208](https://www.amazon.com/Structure-Atonal-Music-Allen-Forte/dp/0300021208)

### Functions

| [`all_pc_combinations`](_autosummary/atonal.base.html.md#atonal.base.all_pc_combinations)([sizes, pcs])                  | Enumerate all pitch-class combinations for the given sizes.                                                                                   |
|-----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|
| [`best_normal_order`](_autosummary/atonal.base.html.md#atonal.base.best_normal_order)(pc_set)                          | Return the best normal order (Forte's packed rotation).                                                                                       |
| [`build_complement_links_df`](_autosummary/atonal.base.html.md#atonal.base.build_complement_links_df)()                        | Links between each set and its complement (half the pairs, undirected).                                                                       |
| [`build_graph`](_autosummary/atonal.base.html.md#atonal.base.build_graph)(voicings, \*[, min_shared_pcs, ...])   | Build an adjacency list over voicings using several criteria.                                                                                 |
| [`build_immediate_subset_links_df`](_autosummary/atonal.base.html.md#atonal.base.build_immediate_subset_links_df)()                  | Hasse-diagram edges: A -> A ∪ {pc} for every missing pc.                                                                                      |
| [`build_k_kh_links_df`](_autosummary/atonal.base.html.md#atonal.base.build_k_kh_links_df)(nodes_df, \*[, kh_only])       | Build K or Kh complex links.                                                                                                                  |
| [`build_pcset_nodes_df`](_autosummary/atonal.base.html.md#atonal.base.build_pcset_nodes_df)()                             | Build nodes_df for all 4096 pc-sets with Forte-style fields.                                                                                  |
| [`build_rp_similarity_links_df`](_autosummary/atonal.base.html.md#atonal.base.build_rp_similarity_links_df)(nodes_df[, ...])      | Build R_p similarity links for sets of a given cardinality.                                                                                   |
| [`build_t_equivalence_links_df`](_autosummary/atonal.base.html.md#atonal.base.build_t_equivalence_links_df)(nodes_df)             | Links between all nodes in the same transposition (T) class.                                                                                  |
| [`build_ti_equivalence_links_df`](_autosummary/atonal.base.html.md#atonal.base.build_ti_equivalence_links_df)(nodes_df)            | Links between all nodes in the same T/I set class (same prime form).                                                                          |
| [`build_z_relation_links_df`](_autosummary/atonal.base.html.md#atonal.base.build_z_relation_links_df)(nodes_df)                | Links for Z-related pairs (same IV, different prime form).                                                                                    |
| [`chord_table`](_autosummary/atonal.base.html.md#atonal.base.chord_table)(\*[, voicings, id_col, index_by, ...]) | Build a chord table with one row per chord.                                                                                                   |
| [`combinatorial_property_hexachord`](_autosummary/atonal.base.html.md#atonal.base.combinatorial_property_hexachord)(pc_set)           | Combinatorial property label for hexachords (cardinality 6).                                                                                  |
| [`compute_links`](_autosummary/atonal.base.html.md#atonal.base.compute_links)(chord_table, \*[, id_col, ...])      | Compute links between chords based on chosen criteria.                                                                                        |
| [`contains_abstract_subset`](_autosummary/atonal.base.html.md#atonal.base.contains_abstract_subset)(superset, subset)         | Check if subset is contained in superset under some T_n or IT_n.                                                                              |
| [`distinct_inversions`](_autosummary/atonal.base.html.md#atonal.base.distinct_inversions)(pc_set)                        | Number of distinct inversions n(I) in the IT-orbit.                                                                                           |
| [`distinct_transpositions`](_autosummary/atonal.base.html.md#atonal.base.distinct_transpositions)(pc_set)                    | Number of distinct transpositions n(T) in the T-orbit.                                                                                        |
| [`expand_with_duplicates`](_autosummary/atonal.base.html.md#atonal.base.expand_with_duplicates)(base_voicing[, ...])        | Given a voicing like (0, 4, 7), add (at most) `max_duplicates` extra notes that duplicate existing pitch classes in nearby octaves.           |
| [`forte_name`](_autosummary/atonal.base.html.md#atonal.base.forte_name)(pc_set)                                 | Return the Forte label for a pc-set, when the Forte class is defined.                                                                         |
| [`generate_default_voicing_space`](_autosummary/atonal.base.html.md#atonal.base.generate_default_voicing_space)()                   | Generate a reasonably rich but still small voicing space:                                                                                     |
| [`generate_graph_default`](_autosummary/atonal.base.html.md#atonal.base.generate_graph_default)()                           | Convenience: generate a default voicing space and link it.                                                                                    |
| [`get_k_complex_size`](_autosummary/atonal.base.html.md#atonal.base.get_k_complex_size)(pc_set)                         | Size of the K complex (includes sets related by abstract inclusion).                                                                          |
| [`int_to_pcset`](_autosummary/atonal.base.html.md#atonal.base.int_to_pcset)(n)                                    | Public alias for bitmap -> tuple.                                                                                                             |
| [`interval_stack_voicings`](_autosummary/atonal.base.html.md#atonal.base.interval_stack_voicings)([root, ...])               | Enumerate voicings by *stacking intervals* above a root, staying within `max_semitones`.                                                      |
| [`interval_vector`](_autosummary/atonal.base.html.md#atonal.base.interval_vector)(pc_set)                            | Compute the interval vector (ic1..ic6) for a pc-set.                                                                                          |
| [`invert`](_autosummary/atonal.base.html.md#atonal.base.invert)(pc_set)                                     | Invert a pc-set about 0 (map p -> -p mod 12).                                                                                                 |
| [`is_codiatonic`](_autosummary/atonal.base.html.md#atonal.base.is_codiatonic)(a, b[, scale_quality, tonic])        | Return True if the union of the pitch classes of chords `a` and `b` can be embedded in a single scale derived from the given `scale_quality`. |
| [`is_subset_pcs`](_autosummary/atonal.base.html.md#atonal.base.is_subset_pcs)(a, b)                                | True if pc(a) is subset of pc(b).                                                                                                             |
| [`is_transpositionally_symmetric`](_autosummary/atonal.base.html.md#atonal.base.is_transpositionally_symmetric)(pc_set)             | True if the set is invariant under some non-zero transposition.                                                                               |
| [`kh_complex_size`](_autosummary/atonal.base.html.md#atonal.base.kh_complex_size)(nexus, \*[, universe_mask])        | Compute Kh-complex size for a nexus set (bitmap int).                                                                                         |
| [`max_invariance_degrees`](_autosummary/atonal.base.html.md#atonal.base.max_invariance_degrees)(pc_set)                     | Maximum invariants under transposition and inversion.                                                                                         |
| [`multiply`](_autosummary/atonal.base.html.md#atonal.base.multiply)(pc_set, n)                                | Multiply all pitch classes by n (mod 12).                                                                                                     |
| [`pc_combinations`](_autosummary/atonal.base.html.md#atonal.base.pc_combinations)(k[, pcs])                          | Enumerate all k-element pitch-class combinations from given pitch classes.                                                                    |
| [`pc_set_convert`](_autosummary/atonal.base.html.md#atonal.base.pc_set_convert)(value, to, \*[, from_repr, ...])    | Convert between pc-set representations.                                                                                                       |
| [`pcset_node_row`](_autosummary/atonal.base.html.md#atonal.base.pcset_node_row)(pc_set, /)                          | Compute a single nodes_df-style row for a pc-set.                                                                                             |
| [`pcset_to_int`](_autosummary/atonal.base.html.md#atonal.base.pcset_to_int)(pcs)                                  | Convert a pc iterable to a 12-bit bitmap int.                                                                                                 |
| [`prime_form`](_autosummary/atonal.base.html.md#atonal.base.prime_form)(pc_set)                                 | Compute the prime form under T/I equivalence.                                                                                                 |
| [`shared_pcs`](_autosummary/atonal.base.html.md#atonal.base.shared_pcs)(a, b)                                   | Number of shared pitch classes between two voicings.                                                                                          |
| [`transitive_closure_links`](_autosummary/atonal.base.html.md#atonal.base.transitive_closure_links)(graph, \*[, ...])         | Compute the transitive closure (a.k.a.                                                                                                        |
| [`transitive_closure_links_df`](_autosummary/atonal.base.html.md#atonal.base.transitive_closure_links_df)(links_df, \*[, ...])   | Transitive closure (completion) for an edge-list DataFrame.                                                                                   |
| [`transitive_reduction_links`](_autosummary/atonal.base.html.md#atonal.base.transitive_reduction_links)(graph, \*[, ...])       | Compute a transitive reduction of a directed graph.                                                                                           |
| [`transitive_reduction_links_df`](_autosummary/atonal.base.html.md#atonal.base.transitive_reduction_links_df)(links_df, \*[, ...]) | Transitive reduction for an edge-list DataFrame.                                                                                              |
| [`transpose`](_autosummary/atonal.base.html.md#atonal.base.transpose)(pc_set, interval)                        | Transpose a pc-set by `interval` modulo 12.                                                                                                   |
| [`transposition_prime_form`](_autosummary/atonal.base.html.md#atonal.base.transposition_prime_form)(pc_set)                   | Compute a canonical representative under transposition (T) only.                                                                              |
| [`validate_prime_forms`](_autosummary/atonal.base.html.md#atonal.base.validate_prime_forms)([nodes_df])                   | Compare atonal prime_form() against Forte canonical forms.                                                                                    |
| [`voice_leading_distance`](_autosummary/atonal.base.html.md#atonal.base.voice_leading_distance)(a, b)                       | A dumb voice-leading distance: compare two voicings of (possibly) the same length, and sum absolute differences between *best-matched* notes. |
| [`z_correspondent_prime_form`](_autosummary/atonal.base.html.md#atonal.base.z_correspondent_prime_form)(pf)                     | Return the Z-correspondent prime form (if any).                                                                                               |

### atonal.base.all_pc_combinations(sizes=(3, 4, 5), pcs=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11))

Enumerate all pitch-class combinations for the given sizes.

```pycon
>>> combos = all_pc_combinations((3, 4))
>>> len(combos)  # 220 + 495 = 715
715
>>> frozenset({0, 3, 7}) in combos
True
```

* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`FrozenSet`](https://docs.python.org/3/library/typing.html#typing.FrozenSet)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]]

### atonal.base.best_normal_order(pc_set)

Return the best normal order (Forte’s packed rotation).

This is the *pre-prime* ordering: a circular permutation of the pcs in
ascending registral order, chosen to be most compact.

Field utility (dataset): “Best Normal Order” provides the canonical
*template ordering* before transposition-to-0, useful for identifying sets
encountered in music.

```pycon
>>> best_normal_order((0, 4, 7))
(0, 4, 7)
>>> best_normal_order((11, 0, 3, 8))  # one valid compact ordering
(8, 11, 0, 3)
```

* **Return type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]

### atonal.base.build_complement_links_df()

Links between each set and its complement (half the pairs, undirected).

* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

### atonal.base.build_graph(voicings, `*`, min_shared_pcs=2, max_vl_distance=None, include_subset_edges=True)

Build an adjacency list over voicings using several criteria.

A directed edge i -> j is created if ANY of the following are true:

> - shared PCs >= min_shared_pcs
> - voice-leading distance <= max_vl_distance (if given)
> - i is pc-subset of j (if include_subset_edges)
* **Parameters:**
  * **voicings** ([`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]]) – list of voicings (each is a tuple of ints)
  * **min_shared_pcs** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – minimum shared pitch classes to create an edge
  * **max_vl_distance** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – max voice-leading distance, or None to ignore
  * **include_subset_edges** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – whether to link subset -> superset
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]]
* **Returns:**
  Dict[node_index, List[node_index]]

```pycon
>>> V = [(0, 4, 7), (0, 5, 7), (0, 4, 7, 11)]
>>> G = build_graph(V, min_shared_pcs=2)
>>> sorted(G[0])
[1, 2]
```

### atonal.base.build_immediate_subset_links_df()

Hasse-diagram edges: A -> A ∪ {pc} for every missing pc.

* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

### atonal.base.build_k_kh_links_df(nodes_df, `*`, kh_only=False)

Build K or Kh complex links.

For K: at least one inclusion relation holds among (A⊂B, A⊂B’, B⊂A, B⊂A’)
For Kh: all four must hold (very restrictive)

Reference: Forte Part 2, §2.2–2.3 (“The subcomplex Kh”, “Set-Complex sizes”)

* **Parameters:**
  * **nodes_df** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – The nodes dataframe
  * **kh_only** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, only return Kh links (all 4 conditions met)
* **Returns:**
  source, target, inclusion_mask
* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

```pycon
>>> # This is expensive, so skipping doctest
```

### atonal.base.build_pcset_nodes_df()

Build nodes_df for all 4096 pc-sets with Forte-style fields.

Returns a pandas DataFrame when pandas is installed.

* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

### atonal.base.build_rp_similarity_links_df(nodes_df, cardinality=None)

Build R_p similarity links for sets of a given cardinality.

Two sets are R_p similar if they share n-1 pitch classes under some T_n or I T_n.

Reference: Forte Part 2, §2.4 (“Similarity relations”)

* **Parameters:**
  * **nodes_df** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – The nodes dataframe
  * **cardinality** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Optional cardinality to filter to (if None, process all)
* **Returns:**
  source, target, max_common
* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

```pycon
>>> # This is expensive, so skipping doctest
```

### atonal.base.build_t_equivalence_links_df(nodes_df)

Links between all nodes in the same transposition (T) class.

This is the relationship you described as “rotation equivalence in $mathbb{Z}_{12}$”.

### Notes

- This differs from [`build_ti_equivalence_links_df()`](_autosummary/atonal.base.html.md#atonal.base.build_ti_equivalence_links_df), which uses T/I.
  Here we do *not* identify inversions.
- By default, uses the `t_prime_form` column computed by nodes builders.

* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

### atonal.base.build_ti_equivalence_links_df(nodes_df)

Links between all nodes in the same T/I set class (same prime form).

* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

### atonal.base.build_z_relation_links_df(nodes_df)

Links for Z-related pairs (same IV, different prime form).

Adds columns: interval_vector, prime_form_a, prime_form_b.

* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

### atonal.base.chord_table(`*`, voicings=None, id_col='id_', index_by='int', include_links=False, link_kinds=None, use_pandas=True, warning_threshold=10000, \*\*link_kwargs)

Build a chord table with one row per chord.

By default, generates the default voicing space from atonal.base.
Each row describes the chord’s internal features: voicing, number of notes,
span, pitch-class set, and interval vector.

If `include_links` is True, link columns are added listing linked chord IDs
according to the specified link kinds.

* **Parameters:**
  * **voicings** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]]]) – list of chord tuples (if None, use generate_default_voicing_space()).
  * **id_col** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – name of the unique ID column.
  * **index_by** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – how to compute chord IDs (“int”, “hash”, or “repr”).
  * **include_links** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – whether to add link columns.
  * **link_kinds** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – types of links to compute if include_links is True
    (e.g., [“shared”, “subset”, “voiceleading”]).
  * **use_pandas** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – return DataFrame if True, otherwise yield dicts.
  * **warning_threshold** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – threshold for warning about large computations.
  * **\*\*link_kwargs** – passed to compute_links for each link kind.
* **Returns:**
  pandas.DataFrame if use_pandas else generator of dicts

```pycon
>>> table = list(chord_table(
...     voicings=[(0, 4, 7), (0, 3, 7), (0, 4, 7, 11)],
...     use_pandas=False
... ))
>>> len(table)
3
>>> table[0]['n_notes']
3
>>> table[0]['span']
7
```

### atonal.base.combinatorial_property_hexachord(pc_set)

Combinatorial property label for hexachords (cardinality 6).

Theoretical utility (Forte Part 1 §1.14): flags hexachords that can form a
12-tone aggregate with one of their own T_n or I T_n transforms.

* **Returns:**
  both T and I combinatorial
  - ‘p’ (prime combinatorial): T combinatorial only
  - ‘i’ (inversion combinatorial): I combinatorial only
  - None: not combinatorial or not a hexachord
* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### atonal.base.compute_links(chord_table, `*`, id_col='id_', kind='shared', min_shared_pcs=2, max_vl_distance=3, universe_pcs=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), reduce_transitive=False, warning_threshold=10000)

Compute links between chords based on chosen criteria.

* **Parameters:**
  * **chord_table** – list of dicts or DataFrame describing chords.
  * **id_col** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – name of chord ID column.
  * **kind** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – 

    link definition - either a string or callable:
    String options:
    - ”shared”: share >= min_shared_pcs pitch classes
    - ”subset”: subset relation in pitch-class space
    - ”voiceleading”: voice-leading distance <= max_vl_distance
    - ”codiatonic”: both chords fit in same major scale

    Callable: custom function with signature:
    : (i: int, j: int, voicings: List, pc_sets: List, \*\*kwargs) -> bool
      where i, j are chord indices, voicings is list of tuples,
      pc_sets is list of pitch-class sets, and kwargs includes
      min_shared_pcs and max_vl_distance
  * **min_shared_pcs** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – threshold for ‘shared’ links
  * **max_vl_distance** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – max distance for ‘voiceleading’ links
  * **reduce_transitive** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – drop the links that a chain of others implies. For links
    that have a direction (‘subset’, ‘subset_kh’ or a callable); with the
    other kinds, which hold both ways, it raises a ValueError. So it does for
    ‘subset’ when two voicings have the same pitch classes.
  * **warning_threshold** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – threshold for warning about large computations
* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`List`](https://docs.python.org/3/library/typing.html#typing.List)]
* **Returns:**
  List of lists of chord IDs (parallel to input rows)

```pycon
>>> rows = [
...     {'id_': 0, 'voicing': (0, 4, 7), 'pitch_classes': [0, 4, 7]},
...     {'id_': 1, 'voicing': (0, 5, 7), 'pitch_classes': [0, 5, 7]},
...     {'id_': 2, 'voicing': (0, 4, 7, 11), 'pitch_classes': [0, 4, 7, 11]},
... ]
>>> links = compute_links(rows, kind="shared", min_shared_pcs=2)
>>> len(links[0]) >= 1  # first chord should link to others
True
```

### atonal.base.contains_abstract_subset(superset, subset)

Check if subset is contained in superset under some T_n or IT_n.

This checks whether the subset can be found within the superset under any
transposition or inversion-transposition operation. More sophisticated than
simple subset checking.

```pycon
>>> contains_abstract_subset((0, 4, 7), (0, 3))  # minor 3rd in major triad
True
>>> contains_abstract_subset((0, 4, 7), (0, 2))  # major 2nd NOT in major triad
False
>>> contains_abstract_subset((0, 2, 4, 5, 7, 9, 11), (0, 4, 7))  # major triad in major scale
True
```

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### atonal.base.distinct_inversions(pc_set)

Number of distinct inversions n(I) in the IT-orbit.

Theoretical utility (Forte Part 1 §1.12): sets that are replicas of their
own inversion (up to transposition) reduce the total number of distinct
forms.

```pycon
>>> distinct_inversions((0, 4, 7))
12
```

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### atonal.base.distinct_transpositions(pc_set)

Number of distinct transpositions n(T) in the T-orbit.

Theoretical utility (Forte Part 1 §1.11): symmetric sets yield fewer than 12
distinct transpositions.

```pycon
>>> distinct_transpositions((0, 4, 7))
12
>>> distinct_transpositions((0, 3, 6, 9))
3
```

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### atonal.base.expand_with_duplicates(base_voicing, max_duplicates=1, within=(0, 24))

Given a voicing like (0, 4, 7), add (at most) `max_duplicates` extra notes
that duplicate existing pitch classes in nearby octaves.

This models the real-life situation where pianists double the root or the
fifth.

* **Parameters:**
  * **base_voicing** ([`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]) – base tuple of pitches (sorted, ascending).
  * **max_duplicates** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – how many extra notes to add at most.
  * **within** ([`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)]) – (lo, hi) absolute pitch bounds.
* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]]
* **Returns:**
  List of voicings, including the original one.

```pycon
>>> expand_with_duplicates((0, 4, 7), max_duplicates=1, within=(0, 12))
[(0, 4, 7), (0, 4, 7, 12)]
```

### atonal.base.forte_name(pc_set)

Return the Forte label for a pc-set, when the Forte class is defined.

### Notes

This module currently stores canonical Forte labels for cardinalities 3..6.
For cardinalities 7..9, the Forte label is derived from the complement’s
class label (same suffix), e.g. 7-35 complements 5-35.

```pycon
>>> forte_name((0, 4, 7))
'3-11'
>>> forte_name((0, 2, 4, 5, 7, 9, 11))
'7-35'
```

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### atonal.base.generate_default_voicing_space()

Generate a reasonably rich but still small voicing space:

- root = 0 (C)
- range = 24 semitones (two octaves)
- allowed intervals = 2, 3, 4, 5, 7
- 3 to 5 notes
- plus optional duplications

```pycon
>>> V = generate_default_voicing_space()
>>> isinstance(V, list) and len(V) > 50
True
```

* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]]

### atonal.base.generate_graph_default()

Convenience: generate a default voicing space and link it.

```pycon
>>> G = generate_graph_default()
>>> len(G) > 50
True
```

* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]]

### atonal.base.get_k_complex_size(pc_set)

Size of the K complex (includes sets related by abstract inclusion).

The K complex is the set of all pitch-class sets that are related to the
given set by abstract inclusion (subset/superset relations under T/I).
This differs from Kh which requires reciprocal complement relations.

```pycon
>>> get_k_complex_size((0, 4, 7))
100
```

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### atonal.base.int_to_pcset(n)

Public alias for bitmap -> tuple.

```pycon
>>> int_to_pcset(145)
(0, 4, 7)
```

* **Return type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]

### atonal.base.interval_stack_voicings(root=0, max_semitones=24, allowed_intervals=(1, 2, 3, 4, 5, 7, 8, 9, 12), max_notes=5, min_notes=2)

Enumerate voicings by *stacking intervals* above a root, staying within
`max_semitones`.

The algorithm:

> - start with [root]
> - at each step add one of allowed_intervals to the *last* pitch
> - stop when adding any allowed interval would go past max_semitones
> - keep sequences whose length is between min_notes and max_notes

This is *exactly* the “fixed root, bounded range, interval stacking”
approach you described.

* **Parameters:**
  * **root** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – base pitch (0 means ‘C’ abstractly).
  * **max_semitones** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – highest allowed pitch = root + max_semitones.
  * **allowed_intervals** ([`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – intervals (in semitones) you can stack.
  * **max_notes** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – maximum size of the voicing.
  * **min_notes** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – minimum size of the voicing.
* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]]
* **Returns:**
  List of tuples, each a voicing like (0, 4, 7) or (0, 5, 9, 12).

```pycon
>>> v = interval_stack_voicings(
...     root=0,
...     max_semitones=12,
...     allowed_intervals=(3, 4, 5),
...     max_notes=4,
...     min_notes=3,
... )
>>> (0, 4, 7) in v or (0, 3, 7) in v
True
```

### atonal.base.interval_vector(pc_set)

Compute the interval vector (ic1..ic6) for a pc-set.

```pycon
>>> interval_vector((0, 4, 7))
(0, 0, 1, 1, 1, 0)
```

* **Return type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)]

### atonal.base.invert(pc_set)

Invert a pc-set about 0 (map p -> -p mod 12).

```pycon
>>> invert((0, 4, 7)) == frozenset({0, 5, 8})
True
```

* **Return type:**
  [`FrozenSet`](https://docs.python.org/3/library/typing.html#typing.FrozenSet)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]

### atonal.base.is_codiatonic(a, b, scale_quality=(0, 2, 4, 5, 7, 9, 11), `*`, tonic=None)

Return True if the union of the pitch classes of chords `a` and `b`
can be embedded in a single scale derived from the given `scale_quality`.

If `tonic` is provided (0–11), only test that transposition of the scale;
otherwise, test all 12 possible transpositions.

* **Parameters:**
  * **a** ([`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]) – chord as a tuple of pitches (any integers)
  * **b** ([`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]) – chord as a tuple of pitches (any integers)
  * **scale_quality** ([`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – sequence of pitch-class intervals for the scale (default: major)
  * **tonic** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – if not None, only use this tonic (0-11), else try all 12 transpositions
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)
* **Returns:**
  True if union of a and b’s pitch classes is a subset of any transposition of the scale.

```pycon
>>> is_codiatonic((0, 4, 7), (2, 5, 9))  # e.g. C major triad + D minor triad, both in C major
True
>>> is_codiatonic((0, 4, 7), (1, 5, 8))  # No two major triads a semitone apart in major scales...
False
>>> is_codiatonic((0, 4, 7), (1, 5, 8), scale_quality=(0,2,3,5,7,8,11))  # ... but in a harmonic minor, there are
True
>>> is_codiatonic((0, 4, 7), (1, 4, 8), tonic=0)  # Only test C major scale
False
>>> is_codiatonic((0, 4, 7), (1, 4, 8), tonic=1)  # Only test C# major scale
False
>>> is_codiatonic((0, 4, 7), (2, 5, 9), tonic=0)  # C major scale, C and Dm triads
True
```

### atonal.base.is_subset_pcs(a, b)

True if pc(a) is subset of pc(b).

```pycon
>>> is_subset_pcs((0, 4, 7), (0, 2, 4, 7, 9))
True
>>> is_subset_pcs((0, 4, 7), (1, 4, 7))
False
```

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### atonal.base.is_transpositionally_symmetric(pc_set)

True if the set is invariant under some non-zero transposition.

```pycon
>>> is_transpositionally_symmetric((0, 3, 6, 9))
True
>>> is_transpositionally_symmetric((0, 4, 7))
False
```

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### atonal.base.kh_complex_size(nexus, `*`, universe_mask=4095)

Compute Kh-complex size for a nexus set (bitmap int).

Uses the operational definition from Forte Part 2 (§2.2–2.3) as summarized
in the notebook request:

A set S is in Kh(T) iff:
: (S ⊆ T or T ⊆ S) AND (S ⊆ T’ or T’ ⊆ S)

where T’ is the complement of T.

Returns the count of S in the 12-tone universe satisfying the condition.

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### atonal.base.max_invariance_degrees(pc_set)

Maximum invariants under transposition and inversion.

Theoretical utility (Forte Part 1 §§1.11–1.12): quantifies how many pitch
classes remain fixed (invariant) under the *best* non-trivial T_n and I T_n.

Returns a dict with keys:

> - max_T_invariance, max_T_invariance_n
> - max_I_invariance, max_I_invariance_n
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`int`](https://docs.python.org/3/builtins/functions.html#int)]

### atonal.base.multiply(pc_set, n)

Multiply all pitch classes by n (mod 12).

The M_n transformation multiplies each pitch class by n modulo 12.
This is useful for extended transformations like T5M7 (transpose 5, multiply by 7).

```pycon
>>> multiply((0, 4, 7), 5) == frozenset({0, 8, 11})
True
>>> multiply((0, 1, 2), 5) == frozenset({0, 5, 10})
True
```

* **Return type:**
  [`FrozenSet`](https://docs.python.org/3/library/typing.html#typing.FrozenSet)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]

### atonal.base.pc_combinations(k, pcs=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11))

Enumerate all k-element pitch-class combinations from given pitch classes.

This corresponds to the “dumb upper bound” level:
choose k from 12, ignore order and octave.

* **Parameters:**
  * **k** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – number of pitch classes to choose (e.g. 3, 4, 5).
  * **pcs** ([`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – iterable of pitch classes to choose from (default 0..11).
* **Return type:**
  [`List`](https://docs.python.org/3/library/typing.html#typing.List)[[`FrozenSet`](https://docs.python.org/3/library/typing.html#typing.FrozenSet)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]]
* **Returns:**
  List of frozensets, each a k-element pc-set.

```pycon
>>> len(pc_combinations(3, range(12)))
220
>>> frozenset({0, 4, 7}) in pc_combinations(3)
True
```

### atonal.base.pc_set_convert(value, to, `*`, from_repr=None, on_error='raise')

Convert between pc-set representations.

Supported reps: ‘int’, ‘tuple’, ‘frozenset’, ‘set’, ‘forte’, ‘prime’.

A universal function to translate between different representations of pc-sets:

- **\`int\`**: Bitmap integer (0 to 4095), where bit `i` is set if pitch class `i` is in the set
- **\`tuple\`**: Sorted tuple of pitch classes, e.g., `(0, 4, 7)`
- **\`frozenset\`** / **\`set\`**: Unordered collection
- **\`forte\`**: Forte name string, e.g., `"4-19"` (only valid for certain sets)
- **\`prime\`**: Prime form tuple (canonical representative of equivalence class)

```pycon
>>> pc_set_convert(145, 'tuple')
(0, 4, 7)
>>> pc_set_convert((0,4,7), 'int')
145
>>> pc_set_convert((0, 4, 7), 'prime')
(0, 3, 7)
>>> pc_set_convert((0,4,7), 'forte')
'3-11'
>>> pc_set_convert('3-11', 'prime')
(0, 3, 7)
```

* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

### atonal.base.pcset_node_row(pc_set, `/`)

Compute a single nodes_df-style row for a pc-set.

This is a convenience helper mirroring the per-row logic of
[`build_pcset_nodes_df()`](_autosummary/atonal.base.html.md#atonal.base.build_pcset_nodes_df) without requiring pandas or enumerating all
4096 sets.

* **Parameters:**
  **pc_set** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – Either a 12-bit bitmap int (0..4095) or an iterable of pitch classes.
* **Return type:**
  [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
* **Returns:**
  * *dict* – A dict compatible with one row of `build_pcset_nodes_df()`.
  *  *>>> row = pcset_node_row((0, 2, 4, 5, 7, 9, 11))*
  *  *>>> row[‘forte_name’]*
  *  *’7-35’*
  *  *>>> row[‘id_’] == pcset_to_int((0, 2, 4, 5, 7, 9, 11))*
  * *True*

### atonal.base.pcset_to_int(pcs)

Convert a pc iterable to a 12-bit bitmap int.

```pycon
>>> pcset_to_int((0, 4, 7))
145
```

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### atonal.base.prime_form(pc_set)

Compute the prime form under T/I equivalence.

Uses best normal order for the set and its inversion, transposes each to 0,
and returns the lexicographically smaller.

```pycon
>>> prime_form((0, 4, 7))
(0, 3, 7)
>>> prime_form(())
()
```

* **Return type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]

### atonal.base.shared_pcs(a, b)

Number of shared pitch classes between two voicings.

```pycon
>>> shared_pcs((0, 4, 7), (0, 7, 11))
2
```

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### atonal.base.transitive_closure_links(graph, `*`, require_dag=True, include_self=False, source_col='source', target_col='target', nodes=None)

Compute the transitive closure (a.k.a. transitive completion) of a digraph.

Input can be either:

- adjacency lists (`Sequence[Sequence[int]]`) indexed by node index
- an edge-list DataFrame (with `source_col`/`target_col` columns)

This adds an edge $u to v$ whenever there exists a directed path from $u$ to
$v$ of length $ge 1$.

### Notes

- For DAGs, this uses an efficient dynamic-programming approach.
- For graphs with cycles, closure is still well-defined (reachability),
  but if `require_dag=True` we raise to avoid surprises.

* **Parameters:**
  * **graph** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – adjacency lists OR a pandas edge list.
  * **require_dag** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – if True, raise ValueError when cycles are detected.
  * **include_self** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – if True, include self-reachability (u -> u).
  * **source_col** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – when `graph` is a DataFrame, the source column name.
  * **target_col** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – when `graph` is a DataFrame, the target column name.
  * **nodes** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`Hashable`](https://docs.python.org/3/library/typing.html#typing.Hashable)]]) – optional explicit node list (DataFrame mode only).
* **Returns:**
  - adjacency list in, adjacency list out
  - DataFrame in, DataFrame out
* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

```pycon
>>> adj = [[1], [2], []]  # 0->1->2
>>> transitive_closure_links(adj)
[[1, 2], [2], []]
```

### atonal.base.transitive_closure_links_df(links_df, `*`, source_col='source', target_col='target', require_dag=True, include_self=False, nodes=None)

Transitive closure (completion) for an edge-list DataFrame.

The returned DataFrame contains only `source_col` and `target_col`.

* **Parameters:**
  * **links_df** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – DataFrame with at least source/target columns.
  * **source_col** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – name of source column.
  * **target_col** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – name of target column.
  * **require_dag** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – if True, refuse cyclic graphs.
  * **include_self** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – if True, include self edges (u -> u).
  * **nodes** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`Hashable`](https://docs.python.org/3/library/typing.html#typing.Hashable)]]) – Optional explicit node list; if None, inferred from edges.
* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)
* **Returns:**
  A pandas DataFrame containing all reachability edges.

### atonal.base.transitive_reduction_links(graph, `*`, require_dag=True, source_col='source', target_col='target', nodes=None)

Compute a transitive reduction of a directed graph.

Input can be either:

- adjacency lists (`Sequence[Sequence[int]]`) indexed by node index
- an edge-list DataFrame (with `source_col`/`target_col` columns)

This removes an edge $u to v$ if there exists an alternate path from $u$ to
$v$ of length $ge 2$.

### Notes

- For DAGs, the transitive reduction is unique.
- For graphs with cycles, transitive reduction is not unique; by default
  this function refuses cyclic graphs.

* **Parameters:**
  * **graph** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – adjacency lists OR a pandas edge list.
  * **require_dag** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – if True, raise ValueError when cycles are detected.
  * **source_col** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – when `graph` is a DataFrame, the source column name.
  * **target_col** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – when `graph` is a DataFrame, the target column name.
  * **nodes** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`Hashable`](https://docs.python.org/3/library/typing.html#typing.Hashable)]]) – optional explicit node list (DataFrame mode only).
* **Returns:**
  - adjacency list in, adjacency list out
  - DataFrame in, DataFrame out
* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)

```pycon
>>> adj = [[1, 2], [2], []]  # 0->1->2 and 0->2 (transitive)
>>> transitive_reduction_links(adj)
[[1], [2], []]
```

### atonal.base.transitive_reduction_links_df(links_df, `*`, source_col='source', target_col='target', require_dag=True, nodes=None)

Transitive reduction for an edge-list DataFrame.

The returned DataFrame contains only `source_col` and `target_col`.

* **Parameters:**
  * **links_df** ([`Any`](https://docs.python.org/3/library/typing.html#typing.Any)) – DataFrame with at least source/target columns.
  * **source_col** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – name of source column.
  * **target_col** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – name of target column.
  * **require_dag** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – if True, refuse cyclic graphs.
  * **nodes** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`Hashable`](https://docs.python.org/3/library/typing.html#typing.Hashable)]]) – Optional explicit node list; if None, inferred from edges.
* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)
* **Returns:**
  A pandas DataFrame with transitively reduced edges.

### atonal.base.transpose(pc_set, interval)

Transpose a pc-set by `interval` modulo 12.

```pycon
>>> transpose((0, 4, 7), 1) == frozenset({1, 5, 8})
True
```

* **Return type:**
  [`FrozenSet`](https://docs.python.org/3/library/typing.html#typing.FrozenSet)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]

### atonal.base.transposition_prime_form(pc_set)

Compute a canonical representative under transposition (T) only.

This corresponds to “rotation equivalence in $mathbb{Z}_{12}$”: two pc-sets are
equivalent iff one is a transposition of the other.

### Notes

- This is *finer* than Forte’s T/I prime form (no inversion folding).

```pycon
>>> # a major scale and one of its transpositions share a T-prime-form
>>> transposition_prime_form((0, 2, 4, 5, 7, 9, 11)) == transposition_prime_form((0, 2, 3, 5, 7, 9, 10))
True
>>> # the harmonic minor is a genuinely different set (not a transposition of major)
>>> transposition_prime_form((0, 2, 4, 5, 7, 9, 11)) == transposition_prime_form((0, 2, 3, 5, 7, 8, 11))
False
```

* **Return type:**
  [`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]

### atonal.base.validate_prime_forms(nodes_df=None)

Compare atonal prime_form() against Forte canonical forms.

This validation function checks that the prime form computation in this
module matches the canonical Forte prime forms for all 208 set classes
(cardinality 3-9), for each of the sets in the class. The canonical forms are a
published list, not computed here.

* **Parameters:**
  **nodes_df** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – Optional pre-built nodes DataFrame, whose `prime_form` column is
  checked too. If None, checks prime_form() alone, on every pc-set.
* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]
* **Returns:**
  None if all prime forms match, otherwise a DataFrame of discrepancies.

```pycon
>>> validate_prime_forms()
```

### atonal.base.voice_leading_distance(a, b)

A dumb voice-leading distance: compare two voicings of (possibly) the same
length, and sum absolute differences between *best-matched* notes.

For simplicity, if lengths differ, we match up to the min length.

This is *not* Tymoczko’s metric, but good enough for building edges.

```pycon
>>> voice_leading_distance((0, 4, 7), (0, 5, 7))
1
```

* **Return type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

### atonal.base.z_correspondent_prime_form(pf)

Return the Z-correspondent prime form (if any).

Z-related pairs share the same interval vector but are not T/I-equivalent.
(Forte Part 1 §1.9)

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`int`](https://docs.python.org/3/builtins/functions.html#int), [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]]


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-23 21:11 UTC** from commit 0d26fb2 on branch main, for **atonal 0.0.9** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 0d26fb245bbf84156781c332a07dd8e4416c8e7b |
| Branch              | main                                     |
| Tags at this commit | 0.0.9                                    |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/atonal     |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/atonal                                                             |
| Run          | 51438695501                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | eb8c14a294e1f0928b6feef8d9ff8d1b927b9826 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                             |
|---------------|-----------------------------|
| theme         | auto (Sphinx theme shibuya) |
| accent        | #3353a0                     |
| api_generator | autosummary                 |
| ignore        | tests/, scrap/, examples/   |
| agent_outputs | true                        |
| aggregates    | md                          |
| ai_artifacts  | true                        |

## Package on PyPI

Latest release: 0.0.9, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/atonal && cd atonal
git checkout 0d26fb245bbf84156781c332a07dd8e4416c8e7b
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


