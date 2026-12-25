port module Session exposing
    ( Flags
    , Model
    , Msg(..)
    , boardOrder
    , called
    , codeFromHash
    , codeFromInput
    , init
    , join
    , lobby
    , newer
    , resize
    , subscriptions
    , toMove
    , update
    , view
    )

{-| Games over the network: a lobby to create or join a session, a waiting
room until every human is ready, then the game seen from one's own seat. The
session is polled every second; the seat is kept in the tab to survive a
reload.
-}

import Api
import Encoders
import Html exposing (Html, button, div, h1, h2, header, input, label, li, main_, option, p, section, select, span, text, ul)
import Html.Attributes exposing (attribute, class, disabled, maxlength, placeholder, readonly, selected, value)
import Html.Events exposing (onClick, onInput, onSubmit)
import Http
import Json.Encode as Encode
import Selection
import Time
import Types exposing (Color, Game, SavedSeat, SeatGrant, SeatKind(..), SessionView)
import View.Board
import View.Factories


{-| Keeps the seat in the tab, or forgets it on `null`.
-}
port saveSeat : Encode.Value -> Cmd msg



-- MODEL


type alias Model =
    { origin : String
    , stage : Stage
    , busy : Bool
    , error : Maybe String
    }


type Stage
    = Lobby { seats : List SeatKind, code : String }
    | Seated Held


{-| `session` is `Nothing` until the server first answers for a seat kept
in the tab.
-}
type alias Held =
    { seat : SavedSeat
    , session : Maybe SessionView
    , selection : Maybe Types.Selection
    }


{-| What the page knows on load: where it is served from, the hash of a
shared link and the seat kept in the tab.
-}
type alias Flags =
    { origin : String
    , hash : String
    , saved : Maybe SavedSeat
    }


lobby : String -> Model
lobby origin =
    { origin = origin
    , stage = Lobby { seats = [ Human, Human ], code = "" }
    , busy = False
    , error = Nothing
    }


{-| Back to the seat kept in the tab, or joining the session of a shared
link; `Nothing` when there is neither.
-}
init : Flags -> Maybe ( Model, Cmd Msg )
init flags =
    let
        linked =
            codeFromHash flags.hash

        joinLinked =
            Maybe.map (join flags.origin) linked

        lobbyModel =
            lobby flags.origin
    in
    case flags.saved of
        Just saved ->
            if linked == Nothing || linked == Just saved.code then
                Just
                    ( { lobbyModel | stage = Seated { seat = saved, session = Nothing, selection = Nothing } }
                    , Api.showSession saved.code Polled
                    )

            else
                joinLinked

        Nothing ->
            joinLinked


{-| Joining the session of `code`, the lobby showing it until the server
answers.
-}
join : String -> String -> ( Model, Cmd Msg )
join origin code =
    let
        lobbyModel =
            lobby origin
    in
    ( { lobbyModel | stage = Lobby { seats = [ Human, Human ], code = code }, busy = True }
    , Api.joinSession code Joined
    )


codeAlphabet : String
codeAlphabet =
    "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


{-| The session code of a `#ABC234` link, case ignored.
-}
codeFromHash : String -> Maybe String
codeFromHash hash =
    if String.startsWith "#" hash then
        codeFromInput (String.dropLeft 1 hash)

    else
        Nothing


{-| A session code as typed, case and surrounding spaces ignored.
-}
codeFromInput : String -> Maybe String
codeFromInput typed =
    let
        code =
            String.toUpper (String.trim typed)
    in
    if String.length code == 6 && String.all (\letter -> String.contains (String.fromChar letter) codeAlphabet) code then
        Just code

    else
        Nothing


{-| The seats of a session of `players`: the chosen kinds kept, new seats
human.
-}
resize : Int -> List SeatKind -> List SeatKind
resize players seats =
    List.take players (seats ++ List.repeat players Human)


{-| Seats from `mine` on, in turn order, around a table of `players`.
-}
boardOrder : Int -> Int -> List Int
boardOrder mine players =
    List.range 0 (players - 1) |> List.map (\offset -> modBy players (mine + offset))


{-| The later of two states of a session, answers arriving out of order.
-}
newer : SessionView -> SessionView -> SessionView
newer current incoming =
    if incoming.version > current.version then
        incoming

    else
        current


{-| Whether `seat` is to move in a game under way.
-}
toMove : Int -> SessionView -> Bool
toMove seat session =
    case session.game of
        Just game ->
            not game.over && game.currentPlayer == seat

        Nothing ->
            False



-- UPDATE


{-| `Acted` answers the seat's own requests, `Polled` the polling.
-}
type Msg
    = SetSeat Int String
    | SetPlayers String
    | SetCode String
    | Create
    | Join
    | Joined (Result Http.Error SeatGrant)
    | Ready
    | Poll
    | Polled (Result Http.Error SessionView)
    | Acted (Result Http.Error SessionView)
    | Pick (Maybe Int) Color
    | Place (Maybe Int)
    | Restart
    | Leave


update : Msg -> Model -> ( Model, Cmd Msg )
update msg model =
    case ( msg, model.stage ) of
        ( SetSeat index kind, Lobby form ) ->
            let
                chosen =
                    if kind == "ai" then
                        Ai

                    else
                        Human

                seats =
                    List.indexedMap
                        (\at current ->
                            if at == index then
                                chosen

                            else
                                current
                        )
                        form.seats
            in
            ( { model | stage = Lobby { form | seats = seats } }, Cmd.none )

        ( SetPlayers players, Lobby form ) ->
            let
                seats =
                    String.toInt players |> Maybe.map (\count -> resize count form.seats) |> Maybe.withDefault form.seats
            in
            ( { model | stage = Lobby { form | seats = seats } }, Cmd.none )

        ( SetCode code, Lobby form ) ->
            ( { model | stage = Lobby { form | code = String.toUpper (String.trim code) } }, Cmd.none )

        ( Create, Lobby form ) ->
            ( { model | busy = True, error = Nothing }, Api.createSession form.seats Joined )

        ( Join, Lobby form ) ->
            case codeFromHash ("#" ++ form.code) of
                Just code ->
                    ( { model | busy = True, error = Nothing }, Api.joinSession code Joined )

                Nothing ->
                    ( { model | error = Just "Le code d'un salon a 6 caractères." }, Cmd.none )

        ( Joined (Ok grant), _ ) ->
            let
                seat =
                    { code = grant.code, seat = grant.seat, token = grant.token }
            in
            ( { model
                | stage = Seated { seat = seat, session = Just grant.session, selection = Nothing }
                , busy = False
                , error = Nothing
              }
            , saveSeat (Encoders.savedSeat seat)
            )

        ( Joined (Err error), _ ) ->
            ( { model | busy = False, error = Just (joinError error) }, Cmd.none )

        ( Ready, Seated seated ) ->
            ( { model | busy = True, error = Nothing }, Api.readySession seated.seat Acted )

        ( Poll, Seated seated ) ->
            ( model, Api.showSession seated.seat.code Polled )

        ( Polled (Ok session), Seated seated ) ->
            ( { model | stage = Seated (accept session seated) }, Cmd.none )

        ( Polled (Err error), Seated _ ) ->
            if error == Http.BadStatus 404 then
                lost model

            else
                -- A poll that fails is retried by the next one.
                ( model, Cmd.none )

        ( Acted (Ok session), Seated seated ) ->
            ( { model | stage = Seated (accept session seated), busy = False, error = Nothing }, Cmd.none )

        ( Acted (Err error), Seated _ ) ->
            if error == Http.BadStatus 404 then
                lost model

            else
                ( { model | busy = False, error = Just (actionError error) }, Cmd.none )

        ( Pick factory color, Seated seated ) ->
            if canPlay model seated then
                ( { model | stage = Seated { seated | selection = Selection.toggle factory color seated.selection } }, Cmd.none )

            else
                ( model, Cmd.none )

        ( Place line, Seated seated ) ->
            case ( seated.selection, Maybe.andThen .game seated.session ) of
                ( Just selection, Just game ) ->
                    let
                        chosen =
                            Selection.place line selection
                    in
                    if canPlay model seated && List.member chosen game.legalMoves then
                        ( { model | stage = Seated { seated | selection = Nothing }, busy = True, error = Nothing }
                        , Api.playSessionMove seated.seat chosen Acted
                        )

                    else
                        ( model, Cmd.none )

                _ ->
                    ( model, Cmd.none )

        ( Restart, Seated seated ) ->
            ( { model | busy = True, error = Nothing }, Api.restartSession seated.seat Acted )

        ( Leave, _ ) ->
            ( model, saveSeat Encode.null )

        _ ->
            ( model, Cmd.none )


{-| Shows `session` when it is newer, dropping tiles in hand once the game
has moved on.
-}
accept : SessionView -> Held -> Held
accept session seated =
    case seated.session of
        Just current ->
            if session.version > current.version then
                { seated | session = Just session, selection = Nothing }

            else
                seated

        Nothing ->
            { seated | session = Just session }


canPlay : Model -> Held -> Bool
canPlay model seated =
    not model.busy && Maybe.map (toMove seated.seat.seat) seated.session == Just True


{-| The session expired or the server restarted: back to the lobby.
-}
lost : Model -> ( Model, Cmd Msg )
lost model =
    ( { model
        | stage = Lobby { seats = [ Human, Human ], code = "" }
        , busy = False
        , error = Just "Salon introuvable : il a expiré ou le serveur a redémarré."
      }
    , saveSeat Encode.null
    )


joinError : Http.Error -> String
joinError error =
    case error of
        Http.BadStatus 404 ->
            "Aucun salon n'a ce code."

        Http.BadStatus 409 ->
            "Ce salon est complet."

        _ ->
            Api.errorMessage error


actionError : Http.Error -> String
actionError error =
    case error of
        Http.BadStatus 409 ->
            "Ce coup n'est plus possible : la partie a avancé."

        _ ->
            Api.errorMessage error


subscriptions : Model -> Sub Msg
subscriptions model =
    case model.stage of
        Seated _ ->
            Time.every 1000 (always Poll)

        Lobby _ ->
            Sub.none



-- VIEW


view : Model -> Html Msg
view model =
    div [ class "app" ]
        [ header [ class "header" ]
            [ h1 [] [ text "Pavage" ]
            , span [ class "muted" ] [ text "en ligne" ]
            , div [ class "controls" ]
                [ button [ class "secondary", onClick Leave ] [ text "Retour au solo" ] ]
            ]
        , case model.error of
            Just error ->
                p [ class "error" ] [ text error ]

            Nothing ->
                text ""
        , case model.stage of
            Lobby form ->
                lobbyView model.busy form

            Seated seated ->
                case seated.session of
                    Just session ->
                        case session.game of
                            Just game ->
                                tableView model seated session game

                            Nothing ->
                                waitingView model seated.seat session

                    Nothing ->
                        p [ class "muted" ] [ text "Chargement…" ]
        ]


lobbyView : Bool -> { seats : List SeatKind, code : String } -> Html Msg
lobbyView busy form =
    main_ [ class "online" ]
        [ section [ class "panel" ]
            [ h2 [] [ text "Créer un salon" ]
            , div [ class "seat-choices" ] (playersChoice (List.length form.seats) :: List.indexedMap seatChoice form.seats)
            , button [ class "action", onClick Create, disabled (busy || not (List.member Human form.seats)) ] [ text "Créer" ]
            ]
        , section [ class "panel" ]
            [ h2 [] [ text "Rejoindre un salon" ]
            , Html.form [ class "join", onSubmit Join ]
                [ input
                    [ class "code-input"
                    , value form.code
                    , onInput SetCode
                    , placeholder "ABC234"
                    , maxlength 6
                    , attribute "aria-label" "Code du salon"
                    ]
                    []
                , button [ class "action", disabled busy ] [ text "Rejoindre" ]
                ]
            ]
        ]


playersChoice : Int -> Html Msg
playersChoice count =
    label []
        [ text "Joueurs "
        , select [ onInput SetPlayers ]
            (List.map
                (\players -> option [ value (String.fromInt players), selected (players == count) ] [ text (String.fromInt players) ])
                [ 2, 3, 4 ]
            )
        ]


seatChoice : Int -> SeatKind -> Html Msg
seatChoice index kind =
    label []
        [ text ("Place " ++ String.fromInt (index + 1) ++ " ")
        , select [ onInput (SetSeat index) ]
            [ option [ value "human", selected (kind == Human) ] [ text "humain" ]
            , option [ value "ai", selected (kind == Ai) ] [ text "IA" ]
            ]
        ]


waitingView : Model -> SavedSeat -> SessionView -> Html Msg
waitingView model seat session =
    let
        ready =
            List.drop seat.seat session.seats |> List.head |> Maybe.map .ready |> Maybe.withDefault False
    in
    main_ [ class "online" ]
        [ section [ class "panel" ]
            [ h2 [] [ text "Salon ", span [ class "code" ] [ text seat.code ] ]
            , p [ class "muted" ]
                [ text
                    (if List.length session.seats > 2 then
                        "Envoie ce lien à tes adversaires :"

                     else
                        "Envoie ce lien à ton adversaire :"
                    )
                ]
            , input [ class "share", readonly True, value (model.origin ++ "/#" ++ seat.code), attribute "aria-label" "Lien du salon" ] []
            , ul [ class "seat-list" ] (List.indexedMap (seatLine (List.length session.seats) seat.seat) session.seats)
            , if ready then
                p [ class "muted" ] [ text "En attente des autres joueurs…" ]

              else
                button [ class "action", onClick Ready, disabled model.busy ] [ text "Prêt" ]
            ]
        ]


seatLine : Int -> Int -> Int -> Types.SeatView -> Html msg
seatLine count mine index seat =
    let
        who =
            if index == mine then
                "toi"

            else if seat.kind == Ai then
                "l'IA"

            else if seat.taken then
                if count > 2 then
                    "un adversaire"

                else
                    "ton adversaire"

            else
                "place libre"

        state =
            if seat.ready then
                "prêt"

            else if seat.taken then
                "pas encore prêt"

            else
                "en attente"
    in
    li [] [ text ("Place " ++ String.fromInt (index + 1) ++ " : " ++ who ++ ", " ++ state) ]


{-| The game seen from one's own seat: one's board first.
-}
tableView : Model -> Held -> SessionView -> Game -> Html Msg
tableView model seated session game =
    let
        mine =
            seated.seat.seat

        playing =
            canPlay model seated
    in
    main_ [ class "layout" ]
        [ div [ class "table" ]
            [ statusLine session mine seated game
            , if game.over then
                finale model session mine game

              else
                text ""
            , View.Factories.view
                { selection = seated.selection
                , hint = Nothing
                , onPick =
                    if playing then
                        Just Pick

                    else
                        Nothing
                }
                game
            , div [ class "boards" ] (List.map (boardView session mine seated playing game) (boardOrder mine (List.length game.players)))
            ]
        ]


{-| How a seat is named, from the point of view of `mine`; with more than
one opponent, by its place.
-}
called : SessionView -> Int -> Int -> String
called session mine seat =
    let
        place =
            if List.length session.seats > 2 then
                " " ++ String.fromInt (seat + 1)

            else
                ""
    in
    if seat == mine then
        "toi"

    else
        case List.drop seat session.seats |> List.head of
            Just { kind, name } ->
                case ( kind, name ) of
                    ( Ai, _ ) ->
                        "l'IA" ++ place

                    ( Human, Just account ) ->
                        account

                    ( Human, Nothing ) ->
                        humanCalled place

            Nothing ->
                humanCalled place


humanCalled : String -> String
humanCalled place =
    if place == "" then
        "ton adversaire"

    else
        "joueur" ++ place


statusLine : SessionView -> Int -> Held -> Game -> Html msg
statusLine session mine seated game =
    let
        message =
            if game.over then
                case game.winner of
                    Just seat ->
                        if seat == mine then
                            "Partie finie : tu gagnes !"

                        else
                            "Partie finie : " ++ capitalize (called session mine seat) ++ " gagne."

                    Nothing ->
                        "Partie finie : égalité."

            else if toMove mine session then
                case seated.selection of
                    Just _ ->
                        "Choisis une ligne ou le plancher."

                    Nothing ->
                        "À toi : choisis des tuiles dans une fabrique ou au centre."

            else
                capitalize (called session mine game.currentPlayer) ++ " joue…"
    in
    div [ class "status" ]
        [ span [ class "round" ] [ text ("Manche " ++ String.fromInt game.round) ]
        , span [] [ text message ]
        ]


boardView : SessionView -> Int -> Held -> Bool -> Game -> Int -> Html Msg
boardView session mine seated playing game seat =
    case List.drop seat game.players |> List.head of
        Just player ->
            View.Board.view
                { name = capitalize (called session mine seat)
                , toMove = not game.over && game.currentPlayer == seat
                , targets =
                    if seat == mine then
                        Selection.targets game.legalMoves seated.selection

                    else
                        []
                , hint = Nothing
                , onPlace =
                    if seat == mine && playing then
                        Just Place

                    else
                        Nothing
                , finish =
                    if game.over then
                        Maybe.map ((==) seat) game.winner

                    else
                        Nothing
                }
                player

        Nothing ->
            text ""


finale : Model -> SessionView -> Int -> Game -> Html Msg
finale model session mine game =
    let
        scoreOf seat =
            List.drop seat game.players |> List.head |> Maybe.map .score |> Maybe.withDefault 0

        ( title, mood ) =
            case game.winner of
                Just seat ->
                    if seat == mine then
                        ( "Victoire !", "won" )

                    else
                        ( capitalize (called session mine seat) ++ " gagne", "lost" )

                Nothing ->
                    ( "Égalité", "draw" )
    in
    div [ class ("finale " ++ mood) ]
        [ p [ class "finale-title" ] [ text title ]
        , p [ class "finale-scores" ]
            [ boardOrder mine (List.length game.players)
                |> List.map (\seat -> capitalize (called session mine seat) ++ " " ++ String.fromInt (scoreOf seat))
                |> String.join " · "
                |> text
            ]
        , button [ class "action", onClick Restart, disabled model.busy ] [ text "Rejouer" ]
        ]


capitalize : String -> String
capitalize word =
    String.toUpper (String.left 1 word) ++ String.dropLeft 1 word
