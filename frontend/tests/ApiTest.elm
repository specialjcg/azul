module ApiTest exposing (suite)

import Api
import Expect
import Http
import Test exposing (Test, describe, test)


suite : Test
suite =
    describe "Api"
        [ test "a game the server no longer knows asks for a new one" <|
            \_ ->
                Api.errorMessage (Http.BadStatus 404)
                    |> Expect.equal Api.lostGameMessage
        , test "other server errors keep their status" <|
            \_ ->
                Api.errorMessage (Http.BadStatus 500)
                    |> Expect.equal "Erreur du serveur (500)."
        ]
