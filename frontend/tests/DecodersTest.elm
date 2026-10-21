module DecodersTest exposing (suite)

import Decoders
import Encoders
import Expect
import Json.Decode as Decode
import Test exposing (Test, describe, test)
import Types exposing (Color(..))
import View.Analysis


gameJson : String
gameJson =
    """
    {"id":1,"round":1,"currentPlayer":0,"over":false,"winner":null,
     "factories":[["blue","red","red","white"],[],[],[],[]],
     "center":[],"firstPlayerTokenInCenter":true,
     "players":[{"score":3,
                 "lines":[{"capacity":1,"color":null,"count":0},{"capacity":2,"color":"black","count":1}],
                 "wall":[{"color":"blue","filled":true}],
                 "floor":{"firstPlayerToken":false,"tiles":["yellow"],"penalty":1}}],
     "legalMoves":[{"factory":0,"color":"red","line":null}]}
    """


analysisJson : String
analysisJson =
    """
    {"value":0.6,"moves":[
      {"move":{"factory":0,"color":"red","line":1},"visits":3,"prior":0.5,"meanValue":0.7},
      {"move":{"factory":null,"color":"red","line":null},"visits":1,"prior":0.1,"meanValue":0.2}]}
    """


suite : Test
suite =
    describe "Decoders"
        [ test "decodes a game as the server sends it" <|
            \_ ->
                Decode.decodeString Decoders.game gameJson
                    |> Result.map (\game -> ( game.factories, game.legalMoves, List.map .score game.players ))
                    |> Expect.equal
                        (Ok
                            ( [ [ Blue, Red, Red, White ], [], [], [], [] ]
                            , [ { factory = Just 0, color = Red, line = Nothing } ]
                            , [ 3 ]
                            )
                        )
        , test "rejects an unknown color" <|
            \_ ->
                Decode.decodeString Decoders.color "\"green\""
                    |> Result.toMaybe
                    |> Expect.equal Nothing
        , test "a move survives encoding then decoding" <|
            \_ ->
                let
                    chosen =
                        { factory = Nothing, color = Yellow, line = Just 4 }
                in
                Decode.decodeValue Decoders.move (Encoders.move chosen)
                    |> Expect.equal (Ok chosen)
        , test "the heatmap shares visits per source and color" <|
            \_ ->
                Decode.decodeString Decoders.analysis analysisJson
                    |> Result.map (View.Analysis.heatmap >> List.map Tuple.second >> List.map (List.drop 2 >> List.head))
                    |> Result.map (\reds -> ( List.head reds, List.reverse reds |> List.head ))
                    |> Expect.equal (Ok ( Just (Just 0.75), Just (Just 0.25) ))
        ]
