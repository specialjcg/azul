module Api exposing (aiMove, analyse, errorMessage, lostGameMessage, newGame, playMove)

import Decoders
import Encoders
import Http
import Json.Encode as Encode
import Types exposing (AiTurn, Analysis, Game, Move)


gameUrl : Game -> String -> String
gameUrl game action =
    "/api/games/" ++ String.fromInt game.id ++ "/" ++ action


newGame : (Result Http.Error Game -> msg) -> Cmd msg
newGame toMsg =
    Http.post
        { url = "/api/games"
        , body = Http.jsonBody (Encode.object [])
        , expect = Http.expectJson toMsg Decoders.game
        }


playMove : Game -> Move -> (Result Http.Error Game -> msg) -> Cmd msg
playMove game chosen toMsg =
    Http.post
        { url = gameUrl game "moves"
        , body = Http.jsonBody (Encoders.move chosen)
        , expect = Http.expectJson toMsg Decoders.game
        }


aiMove : Game -> Int -> (Result Http.Error AiTurn -> msg) -> Cmd msg
aiMove game simulations toMsg =
    Http.post
        { url = gameUrl game "ai"
        , body = Http.jsonBody (Encoders.simulations simulations)
        , expect = Http.expectJson toMsg Decoders.aiTurn
        }


analyse : Game -> Int -> (Result Http.Error Analysis -> msg) -> Cmd msg
analyse game simulations toMsg =
    Http.post
        { url = gameUrl game "analysis"
        , body = Http.jsonBody (Encoders.simulations simulations)
        , expect = Http.expectJson toMsg Decoders.analysis
        }


{-| The server keeps games in memory only, so a restart forgets them.
-}
lostGameMessage : String
lostGameMessage =
    "Partie introuvable : le serveur a redémarré. Lance une nouvelle partie."


errorMessage : Http.Error -> String
errorMessage error =
    case error of
        Http.BadUrl url ->
            "URL invalide : " ++ url

        Http.Timeout ->
            "Le serveur ne répond pas."

        Http.NetworkError ->
            "Serveur injoignable : azul-server tourne-t-il ?"

        Http.BadStatus 404 ->
            lostGameMessage

        Http.BadStatus status ->
            "Erreur du serveur (" ++ String.fromInt status ++ ")."

        Http.BadBody reason ->
            "Réponse illisible : " ++ reason
