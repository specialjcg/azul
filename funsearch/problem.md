# Problem

Azul, two players. A PUCT tree search guided by a trained network (policy logits + value) picks each move. Before the policy softmax, your function `bonus` adds a number to the logit of every legal move of the position being expanded. The search then uses those priors to decide which moves to explore. Your goal is a bonus that makes the search win more often against the same network without bonus, at 64 simulations per move.

A bonus of 0 everywhere leaves the network unchanged: it scores about 50 %. Bonuses are clamped to [-10, 10]. A bonus of +1 multiplies the odds of a move by e. The network is already strong. Useful bonuses correct its systematic blind spots (wasted tiles, floor penalties, end-of-game bonuses, denying the opponent, first-player token timing, ...). They do not replace its judgement.

# Rules

- Write Rust 2024, one file. It must define exactly:
  `pub fn bonus(game: &Game, moves: &[Move]) -> Vec<f32>`
  returning one finite value per move, in the order of `moves`. An answer of the wrong length or with NaN/inf is replaced by zeros and penalised.
- Allowed: `use azul_engine::...;`, the std modules cmp, collections, iter, array, ops, num, f32, f64 (one `use std::x::Y;` per path, no `std::{...}` group), private helper functions, structs, enums, closures, `vec!`/`matches!`/`assert!`.
- Forbidden (the code is rejected before compiling): `unsafe`, `static`, `mod`, attributes `#[...]`, any other macro, files, threads, processes, environment, network.
- It runs at every expanded node: keep it fast (a few microseconds; no game-tree search of your own). It must be deterministic.
- `game` is the position before the move. `game.current_player()` is the one moving. `Game` is `Clone`, and `game.clone().play(m)` returns `Result<(), IllegalMove>`, if you want to look one move ahead.

# Engine API (crate `azul_engine`)

Imports: `azul_engine::{Color, Destination, FactoryId, Game, Move, PlayerId, Row, Score, Source, TileCounts}`; the boards are in `azul_engine::board::{Floor, PatternLines, PlayerBoard, Wall}`. You rarely need to import the board types: methods on the values returned by `game.board(p)` need no import, but `Wall::column_of` does.

```rust
pub enum Color { Blue, Yellow, Red, Black, White }      // Color::ALL, Color::COUNT = 5, c.index()
pub struct Row(u8);    // Row::ALL (5 rows), Row::new(i) -> Option<Row>, r.index(), r.capacity() (= index + 1)
pub struct PlayerId;   // PlayerId::FIRST/SECOND, p.opponent() (2 players), p.index()
pub struct FactoryId;  // f.index()
pub enum Source { Factory(FactoryId), Center }
pub enum Destination { PatternLine(Row), Floor }
pub struct Move { pub source: Source, pub color: Color, pub destination: Destination }
// A move takes every tile of `color` from `source`. They go to `destination`, and the overflow goes to the floor.
// Taking from the center first also takes the first-player token, which goes to the floor.

impl Game {
    fn player_count(&self) -> usize;
    fn players(&self) -> impl Iterator<Item = PlayerId>;
    fn factory_count(&self) -> usize;
    fn current_player(&self) -> PlayerId;
    fn board(&self, player: PlayerId) -> &PlayerBoard;
    fn tiles(&self, source: Source) -> &TileCounts;          // tiles on a factory or in the center
    fn is_first_player_token_in_center(&self) -> bool;
    fn round(&self) -> u8;
    fn legal_moves(&self) -> Vec<Move>;
    fn play(&mut self, chosen: Move) -> Result<(), IllegalMove>;
    fn outcome(&self) -> Option<Outcome>;
}
impl PlayerBoard {
    fn score(&self) -> Score;                 // .value() -> u16
    fn wall(&self) -> &Wall;
    fn pattern_lines(&self) -> &PatternLines;
    fn floor(&self) -> &Floor;
    fn can_receive(&self, row: Row, color: Color) -> bool;
}
impl Wall {
    fn column_of(row: Row, color: Color) -> usize;   // associated fn
    fn has_color(&self, row: Row, color: Color) -> bool;
    fn has_complete_row(&self) -> bool;               // game ends after this round
    fn complete_row_count(&self) -> usize;
    fn end_bonus(&self) -> u16;                       // rows 2, columns 7, colors 10 so far
}
impl PatternLines {
    fn accepts(&self, row: Row, color: Color) -> bool;
    fn content(&self, row: Row) -> Option<(Color, u8)>;   // color and tile count, None if empty
}
impl Floor { fn has_first_player_token(&self) -> bool; fn penalty(&self) -> u16; fn tiles(&self) -> &TileCounts; }
impl TileCounts { fn count(&self, c: Color) -> u8; fn total(&self) -> u8; fn is_empty(&self) -> bool; fn colors(&self) -> impl Iterator<Item = Color>; }
// Floor penalties by slot: -1 -1 -2 -2 -2 -3 -3 (7 slots, extra tiles are lost).
```

# Starting point

```rust
use azul_engine::{Game, Move};

pub fn bonus(_game: &Game, moves: &[Move]) -> Vec<f32> {
    vec![0.0; moves.len()]
}
```
