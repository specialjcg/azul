module HistoryTest exposing (suite)

import Expect
import History exposing (History)
import Test exposing (Test, describe, test)


{-| Steps are told apart by their move's line; the rest does not matter here.
-}
played : List Int -> History Int
played lines =
    List.foldl History.record History.empty lines


suite : Test
suite =
    describe "History"
        [ test "steps read in the order they were played" <|
            \_ ->
                List.map (\at -> History.step at (played [ 1, 2, 3 ])) [ 0, 1, 2, 3 ]
                    |> Expect.equal [ Just 1, Just 2, Just 3, Nothing ]
        , test "stepping back from the end shows the last move" <|
            \_ ->
                History.back (played [ 1, 2, 3 ]) History.end
                    |> History.cursorStep (played [ 1, 2, 3 ])
                    |> Expect.equal (Just 3)
        , test "stepping back stops at the first move" <|
            \_ ->
                History.start
                    |> History.back (played [ 1, 2 ])
                    |> History.cursorStep (played [ 1, 2 ])
                    |> Expect.equal (Just 1)
        , test "stepping forward past the last move reaches the end" <|
            \_ ->
                History.back (played [ 1, 2 ]) History.end
                    |> History.forward (played [ 1, 2 ])
                    |> Expect.equal History.end
        , test "an empty history has nothing to step back to" <|
            \_ ->
                History.back History.empty History.end
                    |> Expect.equal History.end
        , test "the cursor tells its place among the moves" <|
            \_ ->
                [ History.start, History.forward (played [ 1, 2 ]) History.start, History.end ]
                    |> List.map (History.position (played [ 1, 2 ]))
                    |> Expect.equal [ 1, 2, 3 ]
        ]
