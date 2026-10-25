module Api exposing
    ( aiMove
    , analyse
    , createSession
    , errorMessage
    , joinSession
    , logout
    , lostGameMessage
    , me
    , newGame
    , playMove
    , playSessionMove
    , readySession
    , restartSession
    , showSession
    )

import Decoders
import Encoders
import Http
import Json.Encode as Encode
import Types exposing (AiTurn, Analysis, Game, Move, SavedSeat, SeatGrant, SeatKind, SessionView)


gameUrl : Game -> String -> String
gameUrl game action =
    "/api/games/" ++ String.fromInt game.id ++ "/" ++ action


{-| The player logged in at eigenplay; fails for a guest.
-}
me : (Result Http.Error String -> msg) -> Cmd msg
me toMsg =
    Http.get
        { url = "/api/me"
        , expect = Http.expectJson toMsg Decoders.account
        }


{-| Ends the eigenplay session on every eigenplay site.
-}
logout : (Result Http.Error () -> msg) -> Cmd msg
logout toMsg =
    Http.post
        { url = "/api/logout"
        , body = Http.emptyBody
        , expect = Http.expectWhatever toMsg
        }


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


sessionUrl : String -> String -> String
sessionUrl code action =
    "/api/sessions/" ++ code ++ action


createSession : List SeatKind -> (Result Http.Error SeatGrant -> msg) -> Cmd msg
createSession seats toMsg =
    Http.post
        { url = "/api/sessions"
        , body = Http.jsonBody (Encoders.newSession seats)
        , expect = Http.expectJson toMsg Decoders.seatGrant
        }


joinSession : String -> (Result Http.Error SeatGrant -> msg) -> Cmd msg
joinSession code toMsg =
    Http.post
        { url = sessionUrl code "/join"
        , body = Http.emptyBody
        , expect = Http.expectJson toMsg Decoders.seatGrant
        }


showSession : String -> (Result Http.Error SessionView -> msg) -> Cmd msg
showSession code toMsg =
    Http.get
        { url = sessionUrl code ""
        , expect = Http.expectJson toMsg Decoders.sessionView
        }


{-| A request on behalf of `seat`, proven by its token.
-}
asSeat : SavedSeat -> String -> Http.Body -> (Result Http.Error SessionView -> msg) -> Cmd msg
asSeat seat action body toMsg =
    Http.request
        { method = "POST"
        , headers = [ Http.header "X-Seat-Token" seat.token ]
        , url = sessionUrl seat.code action
        , body = body
        , expect = Http.expectJson toMsg Decoders.sessionView
        , timeout = Nothing
        , tracker = Nothing
        }


readySession : SavedSeat -> (Result Http.Error SessionView -> msg) -> Cmd msg
readySession seat =
    asSeat seat "/ready" Http.emptyBody


playSessionMove : SavedSeat -> Move -> (Result Http.Error SessionView -> msg) -> Cmd msg
playSessionMove seat chosen =
    asSeat seat "/moves" (Http.jsonBody (Encoders.move chosen))


restartSession : SavedSeat -> (Result Http.Error SessionView -> msg) -> Cmd msg
restartSession seat =
    asSeat seat "/restart" Http.emptyBody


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
