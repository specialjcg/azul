module Api exposing
    ( aiMove
    , analyse
    , createSession
    , errorMessage
    , joinSession
    , login
    , logout
    , lostGameMessage
    , me
    , newGame
    , passwordRules
    , playMove
    , playSessionMove
    , readySession
    , refusal
    , register
    , restartSession
    , showSession
    )

import Decoders
import Encoders
import Http
import Json.Decode as Decode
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


{-| Logs in with an eigenplay account; the session cookie it sets serves
every eigenplay site. Fails with the reason to show.
-}
login : { email : String, password : String } -> (Result String String -> msg) -> Cmd msg
login credentials toMsg =
    Http.post
        { url = "/auth/login"
        , body = Http.jsonBody (Encoders.credentials credentials)
        , expect = expectAccount toMsg
        }


{-| Creates an eigenplay account and logs in with it.
-}
register : { email : String, username : String, password : String } -> (Result String String -> msg) -> Cmd msg
register registration toMsg =
    Http.post
        { url = "/auth/register"
        , body = Http.jsonBody (Encoders.registration registration)
        , expect = expectAccount toMsg
        }


expectAccount : (Result String String -> msg) -> Http.Expect msg
expectAccount toMsg =
    Http.expectStringResponse toMsg <|
        \response ->
            case response of
                Http.GoodStatus_ _ body ->
                    Decode.decodeString Decoders.authAnswer body
                        |> Result.mapError (\_ -> refusal 200 body)

                Http.BadStatus_ metadata body ->
                    Err (refusal metadata.statusCode body)

                Http.Timeout_ ->
                    Err "Le serveur des comptes ne répond pas."

                Http.NetworkError_ ->
                    Err "Serveur des comptes injoignable."

                Http.BadUrl_ url ->
                    Err ("URL invalide : " ++ url)


passwordRules : String
passwordRules =
    "Mot de passe : 8 caractères au moins, dont une minuscule, une majuscule et un chiffre."


{-| Reason to show for a login or sign-up refused with `status`, from the
`{"error": …}` body of the account server.
-}
refusal : Int -> String -> String
refusal status body =
    let
        reason =
            Decode.decodeString (Decode.field "error" Decode.string) body
                |> Result.withDefault ""
    in
    if status == 429 then
        "Trop d'essais : réessaie dans une minute."

    else if status == 401 && reason == "Account uses OAuth login only" then
        "Ce compte n'a pas de mot de passe : connecte-toi sur eigenplay.com."

    else if status == 401 then
        "E-mail ou mot de passe incorrect."

    else if status == 409 then
        "Cet e-mail a déjà un compte : connecte-toi."

    else if String.startsWith "Password" reason then
        passwordRules

    else if String.startsWith "Username" reason then
        "Le pseudo doit faire de 3 à 30 caractères."

    else if String.startsWith "Invalid email" reason then
        "Adresse e-mail invalide."

    else
        "Connexion impossible (" ++ String.fromInt status ++ ") : réessaie plus tard."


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
