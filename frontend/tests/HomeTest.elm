module HomeTest exposing (suite)

import Expect
import Home exposing (Level(..))
import Session
import Test exposing (Test, describe, test)


suite : Test
suite =
    describe "Home"
        [ test "each level searches with one of the browser's simulation counts" <|
            \_ ->
                List.map Home.simulations [ Easy, Medium, Strong ]
                    |> Expect.equal [ 50, 200, 400 ]
        , test "the medium level is chosen at first" <|
            \_ ->
                Home.init.level
                    |> Expect.equal Medium
        , test "a typed code is read in capitals, spaces around it ignored" <|
            \_ ->
                Session.codeFromInput " abc234 "
                    |> Expect.equal (Just "ABC234")
        , test "a code of the wrong length is refused" <|
            \_ ->
                Session.codeFromInput "ABC23"
                    |> Expect.equal Nothing
        , test "a code with a letter left out of codes is refused" <|
            \_ ->
                Session.codeFromInput "ABC1O4"
                    |> Expect.equal Nothing
        , test "a shared link still reads its code" <|
            \_ ->
                Session.codeFromHash "#abc234"
                    |> Expect.equal (Just "ABC234")
        ]
