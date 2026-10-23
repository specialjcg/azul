port module LocalAi exposing (Purpose(..), Reply, decodeReply, replies, search)

{-| The AI run by the browser: a worker downloads the network once, then
searches the positions of the server's games.
-}

import Decoders
import Json.Decode as Decode exposing (Decoder)
import Json.Encode as Encode
import Types exposing (Analysis)


port localSearch : Encode.Value -> Cmd msg


port localSearchDone : (Decode.Value -> msg) -> Sub msg


{-| What a search is for: the AI's turn, or an analysis for a seat.
-}
type Purpose
    = Turn
    | AnalysisFor Int


{-| The answer to a search of game `game`; the worker echoes the request.
-}
type alias Reply =
    { game : Int
    , purpose : Purpose
    , result : Result String Analysis
    }


search : { game : Int, simulations : Int, purpose : Purpose } -> Cmd msg
search request =
    localSearch
        (Encode.object
            [ ( "game", Encode.int request.game )
            , ( "simulations", Encode.int request.simulations )
            , ( "purpose", encodePurpose request.purpose )
            ]
        )


replies : (Reply -> msg) -> (String -> msg) -> Sub msg
replies toMsg onUnreadable =
    localSearchDone
        (\value ->
            case decodeReply value of
                Ok answer ->
                    toMsg answer

                Err error ->
                    onUnreadable (Decode.errorToString error)
        )


decodeReply : Decode.Value -> Result Decode.Error Reply
decodeReply =
    Decode.decodeValue reply


reply : Decoder Reply
reply =
    Decode.map3 Reply
        (Decode.at [ "request", "game" ] Decode.int)
        (Decode.at [ "request", "purpose" ] purpose)
        (Decode.oneOf
            [ Decode.field "analysis" Decoders.analysis |> Decode.map Ok
            , Decode.field "error" Decode.string |> Decode.map Err
            ]
        )


encodePurpose : Purpose -> Encode.Value
encodePurpose chosen =
    case chosen of
        Turn ->
            Encode.object [ ( "kind", Encode.string "turn" ) ]

        AnalysisFor seat ->
            Encode.object [ ( "kind", Encode.string "analysis" ), ( "seat", Encode.int seat ) ]


purpose : Decoder Purpose
purpose =
    Decode.field "kind" Decode.string
        |> Decode.andThen
            (\kind ->
                case kind of
                    "turn" ->
                        Decode.succeed Turn

                    "analysis" ->
                        Decode.field "seat" Decode.int |> Decode.map AnalysisFor

                    _ ->
                        Decode.fail ("unknown purpose " ++ kind)
            )
