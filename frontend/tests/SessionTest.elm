module SessionTest exposing (suite)

import Decoders
import Encoders
import Expect
import Json.Decode as Decode
import Json.Encode as Encode
import Session
import Test exposing (Test, describe, test)
import Types exposing (SeatKind(..), SessionView)


gameJson : String
gameJson =
    """
    {"id":0,"round":1,"currentPlayer":1,"over":false,"winner":null,
     "factories":[],"center":[],"firstPlayerTokenInCenter":true,
     "players":[],"legalMoves":[]}
    """


sessionJson : String -> String
sessionJson game =
    """
    {"seats":[{"kind":"human","taken":true,"ready":true,"name":"ann"},
              {"kind":"ai","taken":true,"ready":true,"name":null}],
     "game":""" ++ game ++ """,
     "version":4}
    """


grantJson : String
grantJson =
    """{"code":"ABC234","seat":1,"token":"t0k","session":""" ++ sessionJson "null" ++ "}"


decoded : String -> Maybe SessionView
decoded json =
    Decode.decodeString Decoders.sessionView json |> Result.toMaybe


withVersion : Int -> SessionView
withVersion version =
    { seats = [], game = Nothing, version = version }


suite : Test
suite =
    describe "Session"
        [ test "decodes a session waiting for its players" <|
            \_ ->
                decoded (sessionJson "null")
                    |> Expect.equal
                        (Just
                            { seats =
                                [ { kind = Human, taken = True, ready = True, name = Just "ann" }
                                , { kind = Ai, taken = True, ready = True, name = Nothing }
                                ]
                            , game = Nothing
                            , version = 4
                            }
                        )
        , test "decodes the seat a player is given" <|
            \_ ->
                Decode.decodeString Decoders.seatGrant grantJson
                    |> Result.map (\grant -> ( grant.code, grant.seat, grant.token ))
                    |> Expect.equal (Ok ( "ABC234", 1, "t0k" ))
        , test "a new session names who plays each seat" <|
            \_ ->
                Encode.encode 0 (Encoders.newSession [ Human, Ai ])
                    |> Expect.equal """{"seats":["human","ai"]}"""
        , test "a newer session replaces the one shown" <|
            \_ ->
                Session.newer (withVersion 3) (withVersion 4)
                    |> Expect.equal (withVersion 4)
        , test "an older answer arriving late is ignored" <|
            \_ ->
                Session.newer (withVersion 4) (withVersion 3)
                    |> Expect.equal (withVersion 4)
        , test "a seat moves when the game is at its turn" <|
            \_ ->
                decoded (sessionJson gameJson)
                    |> Maybe.map (\session -> ( Session.toMove 0 session, Session.toMove 1 session ))
                    |> Expect.equal (Just ( False, True ))
        , test "no seat moves before the game starts" <|
            \_ ->
                decoded (sessionJson "null")
                    |> Maybe.map (Session.toMove 0)
                    |> Expect.equal (Just False)
        , test "a shared link carries the session code" <|
            \_ ->
                List.map Session.codeFromHash [ "#ABC234", "#abc234", "", "#ABC", "#ABC2340" ]
                    |> Expect.equal [ Just "ABC234", Just "ABC234", Nothing, Nothing, Nothing ]
        , test "a session of four names who plays each seat" <|
            \_ ->
                Encode.encode 0 (Encoders.newSession [ Human, Ai, Ai, Human ])
                    |> Expect.equal """{"seats":["human","ai","ai","human"]}"""
        , test "more players add human seats, the chosen ones kept" <|
            \_ ->
                Session.resize 4 [ Ai, Human ]
                    |> Expect.equal [ Ai, Human, Human, Human ]
        , test "fewer players drop the last seats" <|
            \_ ->
                Session.resize 2 [ Human, Ai, Ai ]
                    |> Expect.equal [ Human, Ai ]
        , test "boards follow turn order from one's own seat" <|
            \_ ->
                Session.boardOrder 2 4
                    |> Expect.equal [ 2, 3, 0, 1 ]
        , test "a seat held by an account goes by its name" <|
            \_ ->
                decoded (sessionJson "null")
                    |> Maybe.map (\session -> ( Session.called session 1 0, Session.called session 0 1 ))
                    |> Expect.equal (Just ( "ann", "l'IA" ))
        , test "a login comes back to the page it left" <|
            \_ ->
                Session.loginUrl "https://azul.eigenplay.com"
                    |> Expect.equal "https://eigenplay.com/?return=https%3A%2F%2Fazul.eigenplay.com%2F"
        , test "a seat kept in the tab comes back" <|
            \_ ->
                let
                    seat =
                        { code = "ABC234", seat = 1, token = "t0k" }
                in
                Encode.encode 0 (Encoders.savedSeat seat)
                    |> Decode.decodeString Decoders.savedSeat
                    |> Expect.equal (Ok seat)
        ]
