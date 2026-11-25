use azul_engine::{Game, Move, PlayerId, Row, Color, Destination, Source, TileCounts};

/// Improved bonus heuristic that prioritizes:
/// 1. Completing rows for end-game bonuses (especially when close to completion)
/// 2. Minimizing floor penalties and avoiding first-player token placement
/// 3. Denying opponent from completing rows
/// 4. Filling pattern lines completely to avoid wasted tiles
/// 5. Strategic early game color balance and row prioritization
pub fn bonus(game: &Game, moves: &[Move]) -> Vec<f32> {
    let mut bonuses = vec![0.0; moves.len()];
    let current_player = game.current_player();
    let board = game.board(current_player);
    let wall = board.wall();
    let pattern_lines = board.pattern_lines();
    let floor = board.floor();
    
    // Check if we're close to completing a row (end-game bonus)
    let completes_row = wall.complete_row_count() >= 4;
    
    // Track opponent's potential completions
    let opponent = current_player.opponent();
    let opponent_board = game.board(opponent);
    let opponent_wall = opponent_board.wall();
    
    for (i, &m) in moves.iter().enumerate() {
        let mut bonus = 0.0f32;
        
        // Bonus for completing rows (end-game)
        if completes_row {
            if let Destination::PatternLine(row) = m.destination {
                // Check if this move completes a row
                if pattern_lines.content(row).map_or(false, |(color, count)| {
                    count + game.tiles(m.source).count(color) == row.capacity()
                }) {
                    bonus += 2.0;
                }
            }
        }
        
        // Bonus for avoiding first-player token in floor (strong penalty)
        if let Destination::Floor = m.destination {
            // Check if this move would put the first-player token on floor
            if game.is_first_player_token_in_center() && 
               game.tiles(m.source).count(Color::White) > 0 {
                bonus += 1.5;
            }
            
            // Also check for losing tiles (penalty of -3/-2/-1 per tile in floor)
            let tiles_in_floor = floor.tiles().total() as i32;
            if tiles_in_floor >= 7 {
                bonus -= 1.0; // penalize if we're already at high floor penalty
            }
        } else {
            // Bonus for moves that avoid floor penalties (if we're not taking from center)
            if let Source::Factory(_) = m.source {
                let tiles_in_floor = floor.tiles().total() as i32;
                if tiles_in_floor < 7 && 
                   !game.tiles(m.source).is_empty() &&
                   game.tiles(m.source).count(Color::White) > 0 {
                    bonus += 0.5; // slightly prefer moves that avoid the first-player token
                }
            }
        }
        
        // Bonus for denying opponent from completing a color
        if let Destination::PatternLine(row) = m.destination {
            if pattern_lines.accepts(row, m.color) {
                // Check if this would prevent opponent from completing the color in their line
                let mut opponent_completing = false;
                for r in Row::ALL {
                    if opponent_board.pattern_lines().content(r).map_or(false, |(c, count)| {
                        c == m.color && count + 1 == r.capacity()
                    }) {
                        opponent_completing = true;
                        break;
                    }
                }
                
                if opponent_completing {
                    bonus += 1.0; // prefer blocking opponent
                }
            }
        }
        
        // Bonus for early game pattern line filling
        if game.round() <= 2 {
            if let Destination::PatternLine(row) = m.destination {
                // Prefer filling earlier rows to leave space for later colors
                if row.index() < 3 {
                    bonus += 0.5;
                }
                
                // Bonus for filling lines that are empty or nearly full
                if pattern_lines.content(row).map_or(true, |(_, count)| {
                    count == 0 || count + 1 >= row.capacity()
                }) {
                    bonus += 0.3;
                }
            }
        }
        
        // Bonus for moves with high tile counts (more impactful)
        let tiles_taken = game.tiles(m.source).count(m.color);
        if tiles_taken > 1 {
            bonus += 0.2 * tiles_taken as f32;
        }
        
        // Bonus for filling pattern lines completely to avoid waste
        if let Destination::PatternLine(row) = m.destination {
            if let Some((color, count)) = pattern_lines.content(row) {
                if color == m.color && count + 1 == row.capacity() {
                    bonus += 1.0; // prefer moves that fill lines completely
                }
            }
        }
        
        bonuses[i] = bonus.clamp(-10.0, 10.0);
    }
    
    bonuses
}
