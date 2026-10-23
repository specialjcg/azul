module History exposing (Cursor, History, back, cursorStep, empty, end, forward, length, position, record, start, step)

{-| The moves of a game in the order they were played, and a cursor to replay
them.
-}


{-| Newest step first, so that recording is cheap.
-}
type History a
    = History (List a)


empty : History a
empty =
    History []


record : a -> History a -> History a
record next (History steps) =
    History (next :: steps)


length : History a -> Int
length (History steps) =
    List.length steps


{-| The step played `at` moves into the game, the first being 0.
-}
step : Int -> History a -> Maybe a
step at ((History steps) as history) =
    if at < 0 || at >= length history then
        Nothing

    else
        List.drop (length history - 1 - at) steps |> List.head


{-| Either before the step at an index, or past the last one.
-}
type Cursor
    = At Int
    | End


start : Cursor
start =
    At 0


end : Cursor
end =
    End


back : History a -> Cursor -> Cursor
back history cursor =
    case cursor of
        End ->
            if length history == 0 then
                End

            else
                At (length history - 1)

        At at ->
            At (max 0 (at - 1))


forward : History a -> Cursor -> Cursor
forward history cursor =
    case cursor of
        At at ->
            if at + 1 >= length history then
                End

            else
                At (at + 1)

        End ->
            End


{-| The step about to be played where the cursor stands, none at the end.
-}
cursorStep : History a -> Cursor -> Maybe a
cursorStep history cursor =
    case cursor of
        At at ->
            step at history

        End ->
            Nothing


{-| Which position the cursor shows, counting from 1 up to the final one.
-}
position : History a -> Cursor -> Int
position history cursor =
    case cursor of
        At at ->
            at + 1

        End ->
            length history + 1
