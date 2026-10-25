module SelectionTest exposing (suite)

import Expect
import Selection
import Test exposing (Test, describe, test)
import Types exposing (Color(..), Move)


redFromFirst : Move -> Bool
redFromFirst candidate =
    candidate.factory == Just 0 && candidate.color == Red


legalMoves : List Move
legalMoves =
    [ { factory = Just 0, color = Red, line = Just 1 }
    , { factory = Just 0, color = Red, line = Nothing }
    , { factory = Just 0, color = Blue, line = Just 2 }
    , { factory = Nothing, color = Red, line = Just 3 }
    ]


suite : Test
suite =
    describe "Selection"
        [ test "picking tiles takes them in hand" <|
            \_ ->
                Selection.toggle (Just 0) Red Nothing
                    |> Expect.equal (Just { factory = Just 0, color = Red })
        , test "picking the same tiles again puts them back" <|
            \_ ->
                Selection.toggle (Just 0) Red (Just { factory = Just 0, color = Red })
                    |> Expect.equal Nothing
        , test "picking other tiles swaps the hand" <|
            \_ ->
                Selection.toggle Nothing Red (Just { factory = Just 0, color = Red })
                    |> Expect.equal (Just { factory = Nothing, color = Red })
        , test "tiles in hand go to the lines their legal moves reach" <|
            \_ ->
                Selection.targets legalMoves (Just { factory = Just 0, color = Red })
                    |> Expect.equal (List.filter redFromFirst legalMoves |> List.map .line)
        , test "an empty hand reaches no line" <|
            \_ ->
                Selection.targets legalMoves Nothing
                    |> Expect.equal []
        , test "placing tiles in hand makes their move" <|
            \_ ->
                Selection.place (Just 2) { factory = Just 0, color = Blue }
                    |> Expect.equal { factory = Just 0, color = Blue, line = Just 2 }
        ]
