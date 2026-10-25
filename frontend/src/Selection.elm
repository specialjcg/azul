module Selection exposing (place, targets, toggle)

{-| Tiles a player takes in hand before placing them on a line.
-}

import Types exposing (Color, Move, Selection)


{-| Takes the tiles of `color` from `factory`, or puts them back when they are
already in hand.
-}
toggle : Maybe Int -> Color -> Maybe Selection -> Maybe Selection
toggle factory color hand =
    let
        picked =
            { factory = factory, color = color }
    in
    if hand == Just picked then
        Nothing

    else
        Just picked


{-| Lines the tiles in hand may go to among `legalMoves`, `Nothing` for the
floor.
-}
targets : List Move -> Maybe Selection -> List (Maybe Int)
targets legalMoves hand =
    case hand of
        Just selection ->
            legalMoves
                |> List.filter (\candidate -> candidate.factory == selection.factory && candidate.color == selection.color)
                |> List.map .line

        Nothing ->
            []


place : Maybe Int -> Selection -> Move
place line selection =
    { factory = selection.factory, color = selection.color, line = line }
