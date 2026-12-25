module Main exposing (main)

import Api
import Browser
import Decoders
import History exposing (History)
import Home
import Html exposing (Html, button, div, h1, header, label, main_, option, p, select, span, text)
import Html.Attributes exposing (attribute, class, disabled, selected, style, value)
import Html.Events exposing (onClick, onInput)
import Http
import Json.Decode as Decode
import LocalAi
import Login
import Process
import Selection
import Session
import Task
import Types exposing (AiTurn, Analysis, Color, Game, Move, Selection)
import View.Analysis
import View.Board
import View.Factories
import View.Tile as Tile


main : Program Decode.Value Model Msg
main =
    Browser.element
        { init = init
        , update = update
        , view = view
        , subscriptions = subscriptions
        }


subscriptions : Model -> Sub Msg
subscriptions model =
    Sub.batch
        [ LocalAi.replies GotLocalSearch LocalAiFailed
        , case model.online of
            Just online ->
                Sub.map OnlineMsg (Session.subscriptions online)

            Nothing ->
                Sub.none
        ]



-- MODEL


{-| `analysis` remembers the seat its values are for. `watching` is set while
the AI plays both seats; `tick` tells the AI's latest scheduled turn from
older ones. `replay` stays at the end until a finished game is replayed.
`online` is set while playing over the network, the solo game kept aside.
`account` names the player logged in at eigenplay, `Nothing` for a guest;
`login` is the form shown while logging in. `screen` tells the first page
from the solo game.
-}
type alias Model =
    { screen : Screen
    , home : Home.Model
    , game : Maybe Game
    , analysis : Maybe ( Int, Analysis )
    , selection : Maybe Selection
    , hint : Maybe Move
    , engine : Engine
    , simulations : Int
    , humanSeat : Int
    , watching : Maybe { paused : Bool }
    , delay : Float
    , tick : Int
    , history : History Step
    , replay : History.Cursor
    , thinking : Bool
    , error : Maybe String
    , origin : String
    , online : Maybe Session.Model
    , account : Maybe String
    , login : Maybe Login.Model
    , network : Maybe String
    }


type Screen
    = HomeScreen
    | SoloScreen


{-| A move as it was played: the position before it and, when one was asked
for, the analysis of that position.
-}
type alias Step =
    { before : Game
    , move : Move
    , analysis : Maybe Analysis
    }


{-| Milliseconds between two moves while the AI plays both seats.
-}
delayChoices : List Float
delayChoices =
    [ 500, 1000, 2000 ]


{-| Where the AI searches: the server is a small machine, the browser
downloads the network once and searches faster.
-}
type Engine
    = OnServer
    | InBrowser


simulationChoices : Engine -> List Int
simulationChoices engine =
    case engine of
        OnServer ->
            [ 10, 30, 60 ]

        InBrowser ->
            [ 50, 200, 400 ]


defaultSimulations : Engine -> Int
defaultSimulations engine =
    case engine of
        OnServer ->
            30

        InBrowser ->
            200


{-| The page passes its origin, the hash of a shared link and the seat kept
in the tab.
-}
flagsDecoder : Decode.Decoder Session.Flags
flagsDecoder =
    Decode.map3 Session.Flags
        (Decode.field "origin" Decode.string)
        (Decode.field "hash" Decode.string)
        (Decode.maybe (Decode.field "seat" Decoders.savedSeat))


{-| The generation of the network the server plays, which the deployment
writes into the page in place of "dev".
-}
networkName : Decode.Value -> Maybe String
networkName value =
    case Decode.decodeValue (Decode.field "network" Decode.string) value of
        Ok "dev" ->
            Nothing

        Ok name ->
            Just name

        Err _ ->
            Nothing


init : Decode.Value -> ( Model, Cmd Msg )
init value =
    let
        flags =
            Decode.decodeValue flagsDecoder value
                |> Result.withDefault { origin = "", hash = "", saved = Nothing }

        ( online, onlineCmd ) =
            case Session.init flags of
                Just ( model, cmd ) ->
                    ( Just model, Cmd.map OnlineMsg cmd )

                Nothing ->
                    ( Nothing, Cmd.none )
    in
    ( { screen = HomeScreen
      , home = Home.init
      , game = Nothing
      , analysis = Nothing
      , selection = Nothing
      , hint = Nothing
      , engine = InBrowser
      , simulations = defaultSimulations InBrowser
      , humanSeat = 0
      , watching = Nothing
      , delay = 1000
      , tick = 0
      , history = History.empty
      , replay = History.end
      , thinking = False
      , error = Nothing
      , origin = flags.origin
      , online = online
      , account = Nothing
      , login = Nothing
      , network = networkName value
      }
    , Cmd.batch [ Api.me GotAccount, onlineCmd ]
    )



-- UPDATE


type Msg
    = NewGame
    | SwapSeats
    | SetEngine String
    | SetSimulations String
    | GotGame (Result Http.Error Game)
    | GotAccount (Result Http.Error String)
    | OpenLogin
    | LoginMsg Login.Msg
    | LogOut
    | LoggedOut (Result Http.Error ())
    | Pick (Maybe Int) Color
    | Place (Maybe Int)
    | PlayMove Move
    | Played Move (Result Http.Error Game)
    | GotAiTurn (Result Http.Error AiTurn)
    | GotLocalSearch LocalAi.Reply
    | LocalAiFailed String
    | GotLocalAiGame Move Analysis (Result Http.Error Game)
    | Analyse
    | GotAnalysis Int (Result Http.Error Analysis)
    | Hint Move
    | Watch
    | TogglePause
    | StepOnce
    | StopWatching
    | SetDelay String
    | AiTurn Int
    | ReplayTo Navigation
    | GoOnline
    | GoHome
    | HomeMsg Home.Msg
    | OnlineMsg Session.Msg


type Navigation
    = First
    | Back
    | Forward
    | Last


update : Msg -> Model -> ( Model, Cmd Msg )
update msg model =
    case msg of
        GotAccount result ->
            ( { model | account = Result.toMaybe result }, Cmd.none )

        OpenLogin ->
            ( { model | login = Just Login.init }, Cmd.none )

        LoginMsg sub ->
            case model.login of
                Just login ->
                    case Login.update sub login of
                        ( Login.Open next, cmd ) ->
                            ( { model | login = Just next }, Cmd.map LoginMsg cmd )

                        ( Login.Closed, _ ) ->
                            ( { model | login = Nothing }, Cmd.none )

                        ( Login.LoggedIn name, _ ) ->
                            ( { model | login = Nothing, account = Just name }, Cmd.none )

                Nothing ->
                    ( model, Cmd.none )

        LogOut ->
            ( model, Api.logout LoggedOut )

        LoggedOut _ ->
            ( { model | account = Nothing }, Cmd.none )

        GoOnline ->
            ( { model | online = Just (Session.lobby model.origin) }, Cmd.none )

        GoHome ->
            ( { model | screen = HomeScreen, watching = Nothing, selection = Nothing }, Cmd.none )

        HomeMsg sub ->
            case Home.update sub model.home of
                Home.Stay home ->
                    ( { model | home = home }, Cmd.none )

                Home.PlayAgainstAi simulations ->
                    update NewGame
                        { model
                            | screen = SoloScreen
                            , engine = InBrowser
                            , simulations = simulations
                            , watching = Nothing
                        }

                Home.CreateSession ->
                    update GoOnline model

                Home.JoinSession code ->
                    let
                        ( online, cmd ) =
                            Session.join model.origin code
                    in
                    ( { model | online = Just online }, Cmd.map OnlineMsg cmd )

        OnlineMsg Session.Leave ->
            case model.online of
                Just online ->
                    Session.update Session.Leave online
                        |> Tuple.second
                        |> Cmd.map OnlineMsg
                        |> Tuple.pair { model | online = Nothing, screen = HomeScreen }

                Nothing ->
                    ( model, Cmd.none )

        OnlineMsg sub ->
            case model.online of
                Just online ->
                    Session.update sub online
                        |> Tuple.mapBoth (\next -> { model | online = Just next }) (Cmd.map OnlineMsg)

                Nothing ->
                    ( model, Cmd.none )

        NewGame ->
            ( { model
                | thinking = True
                , analysis = Nothing
                , selection = Nothing
                , hint = Nothing
                , tick = model.tick + 1
                , history = History.empty
                , replay = History.end
              }
            , Api.newGame GotGame
            )

        SwapSeats ->
            update NewGame { model | humanSeat = 1 - model.humanSeat }

        SetEngine choice ->
            let
                engine =
                    if choice == "server" then
                        OnServer

                    else
                        InBrowser
            in
            ( { model | engine = engine, simulations = defaultSimulations engine }, Cmd.none )

        SetSimulations choice ->
            ( { model | simulations = String.toInt choice |> Maybe.withDefault model.simulations }
            , Cmd.none
            )

        GotGame (Ok game) ->
            continue { model | selection = Nothing, hint = Nothing, error = Nothing } game

        GotGame (Err error) ->
            ( { model | thinking = False, error = Just (Api.errorMessage error) }, Cmd.none )

        Pick factory color ->
            ( { model | selection = Selection.toggle factory color model.selection }, Cmd.none )

        Place line ->
            case model.selection of
                Just selection ->
                    update (PlayMove (Selection.place line selection)) model

                Nothing ->
                    ( model, Cmd.none )

        PlayMove chosen ->
            case model.game of
                Just game ->
                    if humanToMove model game && List.member chosen game.legalMoves then
                        ( { model | thinking = True, selection = Nothing, hint = Nothing }
                        , Api.playMove game chosen (Played chosen)
                        )

                    else
                        ( model, Cmd.none )

                Nothing ->
                    ( model, Cmd.none )

        Played chosen (Ok game) ->
            case model.game of
                Just before ->
                    let
                        analysis =
                            case model.analysis of
                                Just ( seat, analysed ) ->
                                    if seat == before.currentPlayer then
                                        Just analysed

                                    else
                                        Nothing

                                Nothing ->
                                    Nothing
                    in
                    continue
                        { model
                            | selection = Nothing
                            , hint = Nothing
                            , error = Nothing
                            , history = History.record { before = before, move = chosen, analysis = analysis } model.history
                        }
                        game

                Nothing ->
                    ( model, Cmd.none )

        Played _ (Err error) ->
            ( { model | thinking = False, error = Just (Api.errorMessage error) }, Cmd.none )

        GotAiTurn (Ok turn) ->
            aiPlayed model turn.played turn.analysis turn.game

        GotAiTurn (Err error) ->
            ( { model | thinking = False, error = Just (Api.errorMessage error) }, Cmd.none )

        GotLocalSearch reply ->
            case ( model.game, reply.result ) of
                ( Just game, Ok analysis ) ->
                    if game.id /= reply.game then
                        ( model, Cmd.none )

                    else
                        case ( reply.purpose, List.head analysis.moves ) of
                            ( LocalAi.Turn, Just best ) ->
                                ( model, Api.playMove game best.move (GotLocalAiGame best.move analysis) )

                            ( LocalAi.Turn, Nothing ) ->
                                ( { model | thinking = False }, Cmd.none )

                            ( LocalAi.AnalysisFor seat, _ ) ->
                                ( { model | thinking = False, analysis = Just ( seat, analysis ), hint = Nothing }, Cmd.none )

                ( _, Err error ) ->
                    update (LocalAiFailed error) model

                ( Nothing, Ok _ ) ->
                    ( model, Cmd.none )

        LocalAiFailed error ->
            ( { model | thinking = False, error = Just error }, Cmd.none )

        GotLocalAiGame played analysis (Ok game) ->
            aiPlayed model played analysis game

        GotLocalAiGame _ _ (Err error) ->
            ( { model | thinking = False, error = Just (Api.errorMessage error) }, Cmd.none )

        Analyse ->
            case model.game of
                Just game ->
                    ( { model | thinking = True }
                    , case model.engine of
                        OnServer ->
                            Api.analyse game model.simulations (GotAnalysis game.currentPlayer)

                        InBrowser ->
                            LocalAi.search
                                { game = game.id
                                , simulations = model.simulations
                                , purpose = LocalAi.AnalysisFor game.currentPlayer
                                }
                    )

                Nothing ->
                    ( model, Cmd.none )

        GotAnalysis seat (Ok analysis) ->
            ( { model | thinking = False, analysis = Just ( seat, analysis ), hint = Nothing }, Cmd.none )

        GotAnalysis _ (Err error) ->
            ( { model | thinking = False, error = Just (Api.errorMessage error) }, Cmd.none )

        Hint chosen ->
            ( { model
                | hint =
                    if model.hint == Just chosen then
                        Nothing

                    else
                        Just chosen
              }
            , Cmd.none
            )

        Watch ->
            case model.game of
                Just game ->
                    continue { model | watching = Just { paused = False }, selection = Nothing } game

                Nothing ->
                    ( model, Cmd.none )

        TogglePause ->
            case ( model.watching, model.game ) of
                ( Just { paused }, Just game ) ->
                    let
                        toggled =
                            { model | watching = Just { paused = not paused }, tick = model.tick + 1 }
                    in
                    if paused && not model.thinking then
                        continue toggled game

                    else
                        ( toggled, Cmd.none )

                _ ->
                    ( model, Cmd.none )

        StepOnce ->
            case model.game of
                Just game ->
                    if not model.thinking && not game.over then
                        askAi model game

                    else
                        ( model, Cmd.none )

                Nothing ->
                    ( model, Cmd.none )

        StopWatching ->
            ( { model
                | watching = Nothing
                , tick = model.tick + 1
                , humanSeat =
                    case model.game of
                        Just game ->
                            if game.over then
                                model.humanSeat

                            else
                                game.currentPlayer

                        Nothing ->
                            model.humanSeat
              }
            , Cmd.none
            )

        SetDelay choice ->
            ( { model | delay = String.toFloat choice |> Maybe.withDefault model.delay }, Cmd.none )

        AiTurn tick ->
            case ( model.game, model.watching ) of
                ( Just game, Just { paused } ) ->
                    if tick == model.tick && not paused && not model.thinking && not game.over then
                        askAi model game

                    else
                        ( model, Cmd.none )

                _ ->
                    ( model, Cmd.none )

        ReplayTo navigation ->
            ( { model
                | hint = Nothing
                , replay =
                    case navigation of
                        First ->
                            if History.length model.history == 0 then
                                History.end

                            else
                                History.start

                        Back ->
                            History.back model.history model.replay

                        Forward ->
                            History.forward model.history model.replay

                        Last ->
                            History.end
              }
            , Cmd.none
            )


{-| Shows `game`, then lets the AI play while it is its turn: at once against
the human, after `delay` when it plays both seats and is not paused.
-}
continue : Model -> Game -> ( Model, Cmd Msg )
continue model game =
    let
        next =
            { model | game = Just game, thinking = False }
    in
    if game.over || humanToMove model game then
        ( next, Cmd.none )

    else
        case model.watching of
            Just { paused } ->
                if paused then
                    ( next, Cmd.none )

                else
                    ( { next | tick = model.tick + 1 }
                    , Process.sleep model.delay |> Task.perform (\_ -> AiTurn (model.tick + 1))
                    )

            Nothing ->
                askAi next game


askAi : Model -> Game -> ( Model, Cmd Msg )
askAi model game =
    ( { model | thinking = True }
    , case model.engine of
        OnServer ->
            Api.aiMove game model.simulations GotAiTurn

        InBrowser ->
            LocalAi.search { game = game.id, simulations = model.simulations, purpose = LocalAi.Turn }
    )


{-| Shows the AI's move `played`, chosen after `analysis`; a move for a game
left since is dropped.
-}
aiPlayed : Model -> Move -> Analysis -> Game -> ( Model, Cmd Msg )
aiPlayed model played analysis game =
    case model.game of
        Just before ->
            if before.id /= game.id then
                ( model, Cmd.none )

            else
                continue
                    { model
                        | analysis = Just ( before.currentPlayer, analysis )
                        , hint = Just played
                        , history = History.record { before = before, move = played, analysis = Just analysis } model.history
                    }
                    game

        Nothing ->
            ( model, Cmd.none )


humanToMove : Model -> Game -> Bool
humanToMove model game =
    model.watching == Nothing && model.replay == History.end && not game.over && game.currentPlayer == model.humanSeat



-- VIEW


view : Model -> Html Msg
view model =
    case model.online of
        Just online ->
            Html.map OnlineMsg (Session.view online)

        Nothing ->
            case model.screen of
                HomeScreen ->
                    homeView model

                SoloScreen ->
                    soloView model


homeView : Model -> Html Msg
homeView model =
    div [ class "app" ]
        [ header [ class "header" ]
            [ h1 [] [ text "Pavage" ]
            , div [ class "controls" ] [ accountView model ]
            ]
        , errorView model
        , loginView model
        , Html.map HomeMsg (Home.view model.home)
        ]


errorView : Model -> Html Msg
errorView model =
    case model.error of
        Just error ->
            p [ class "error" ] [ text error ]

        Nothing ->
            text ""


loginView : Model -> Html Msg
loginView model =
    case model.login of
        Just login ->
            Html.map LoginMsg (Login.view login)

        Nothing ->
            text ""


soloView : Model -> Html Msg
soloView model =
    div [ class "app" ]
        [ headerView model
        , errorView model
        , loginView model
        , case model.game of
            Just game ->
                case History.cursorStep model.history model.replay of
                    Just step ->
                        gameView
                            { model
                                | analysis = Maybe.map (Tuple.pair step.before.currentPlayer) step.analysis
                                , hint = Just (Maybe.withDefault step.move model.hint)
                            }
                            step.before
                            (Just step.before.currentPlayer)

                    Nothing ->
                        gameView model game (Maybe.map Tuple.first model.analysis)

            Nothing ->
                p [ class "muted" ] [ text "Chargement…" ]
        ]


headerView : Model -> Html Msg
headerView model =
    header [ class "header" ]
        [ button [ class "secondary", onClick GoHome ] [ text "← Accueil" ]
        , h1 [] [ text "Pavage" ]
        , span [ class "muted" ]
            [ text
                (case model.network of
                    Just name ->
                        "contre le réseau " ++ name ++ " (PUCT)"

                    Nothing ->
                        "contre le réseau (PUCT)"
                )
            ]
        , div [ class "controls" ]
            ([ label []
                [ text "IA "
                , select [ onInput SetEngine, disabled model.thinking ]
                    [ option [ value "browser", selected (model.engine == InBrowser) ] [ text "navigateur" ]
                    , option [ value "server", selected (model.engine == OnServer) ] [ text "serveur" ]
                    ]
                ]
             , label []
                [ text "Simulations "
                , select [ onInput SetSimulations ]
                    (List.map (simulationOption model.simulations) (simulationChoices model.engine))
                ]
             ]
                ++ seatControls model
                ++ [ button [ class "secondary", onClick GoOnline ] [ text "Jouer en ligne" ]
                   , button [ class "action", onClick NewGame, disabled model.thinking ] [ text "Nouvelle partie" ]
                   , accountView model
                   ]
            )
        ]


accountView : Model -> Html Msg
accountView model =
    case model.account of
        Just name ->
            span [ class "account" ]
                [ text name
                , button [ class "secondary", onClick LogOut ] [ text "Se déconnecter" ]
                ]

        Nothing ->
            button [ class "secondary", onClick OpenLogin, disabled (model.login /= Nothing) ] [ text "Se connecter" ]


seatControls : Model -> List (Html Msg)
seatControls model =
    case model.watching of
        Nothing ->
            [ button [ class "secondary", onClick SwapSeats, disabled model.thinking ]
                [ text
                    (if model.humanSeat == 0 then
                        "Laisser l'IA commencer"

                     else
                        "Commencer moi-même"
                    )
                ]
            , button [ class "secondary", onClick Watch, disabled model.thinking ] [ text "IA contre IA" ]
            ]

        Just { paused } ->
            [ label []
                [ text "Délai "
                , select [ onInput SetDelay ] (List.map (delayOption model.delay) delayChoices)
                ]
            , button [ class "secondary", onClick TogglePause ]
                [ text
                    (if paused then
                        "Reprendre"

                     else
                        "Pause"
                    )
                ]
            , button [ class "secondary", onClick StepOnce, disabled (not paused || model.thinking) ] [ text "Pas à pas" ]
            , button [ class "secondary", onClick StopWatching, disabled model.thinking ] [ text "Arrêter" ]
            ]


delayOption : Float -> Float -> Html Msg
delayOption current delay =
    option [ value (String.fromFloat delay), selected (delay == current) ]
        [ text (String.replace "." "," (String.fromFloat (delay / 1000)) ++ " s") ]


simulationOption : Int -> Int -> Html Msg
simulationOption current count =
    option [ value (String.fromInt count), selected (count == current) ] [ text (String.fromInt count) ]


{-| `hintSeat` is the seat whose board shows the hinted line.
-}
gameView : Model -> Game -> Maybe Int -> Html Msg
gameView model game hintSeat =
    let
        humanTurn =
            humanToMove model game && not model.thinking

        aiSeat =
            1 - model.humanSeat
    in
    main_ [ class "layout" ]
        [ div [ class "table" ]
            [ statusLine model game
            , replayBar model
            , if game.over then
                finale model game

              else
                text ""
            , View.Factories.view
                { selection = model.selection
                , hint = model.hint
                , onPick =
                    if humanTurn then
                        Just Pick

                    else
                        Nothing
                }
                game
            , div [ class "boards" ]
                [ boardView model game hintSeat model.humanSeat
                , boardView model game hintSeat aiSeat
                ]
            ]
        , View.Analysis.view
            { perspective =
                case model.analysis of
                    Just ( seat, _ ) ->
                        if model.watching == Nothing && seat == model.humanSeat then
                            "Tes chances"

                        else
                            "Chances de " ++ seatName model seat

                    Nothing ->
                        ""
            , hint = model.hint
            , thinking = model.thinking
            , onHint = Hint
            , onPlay =
                case model.analysis of
                    Just ( seat, _ ) ->
                        if humanTurn && seat == model.humanSeat then
                            Just PlayMove

                        else
                            Nothing

                    Nothing ->
                        Nothing
            , onAnalyse =
                if humanTurn then
                    Just Analyse

                else
                    Nothing
            }
            (Maybe.map Tuple.second model.analysis)
        ]


seatName : Model -> Int -> String
seatName model seat =
    if model.watching /= Nothing then
        "l'IA " ++ String.fromInt (seat + 1)

    else if seat == model.humanSeat then
        "toi"

    else
        "l'IA"


statusLine : Model -> Game -> Html Msg
statusLine model game =
    let
        message =
            if model.replay /= History.end then
                "Relecture : au tour de " ++ seatName model game.currentPlayer ++ "."

            else if game.over then
                case game.winner of
                    Just seat ->
                        if model.watching == Nothing && seat == model.humanSeat then
                            "Partie finie : tu gagnes !"

                        else
                            "Partie finie : " ++ seatName model seat ++ " gagne."

                    Nothing ->
                        "Partie finie : égalité."

            else if model.thinking then
                capitalize (seatName model game.currentPlayer) ++ " réfléchit…"

            else if model.watching == Just { paused = True } then
                "En pause."

            else if model.watching /= Nothing then
                capitalize (seatName model game.currentPlayer) ++ " va jouer…"

            else
                case model.selection of
                    Just _ ->
                        "Choisis une ligne ou le plancher."

                    Nothing ->
                        "À toi : choisis des tuiles dans une fabrique ou au centre."
    in
    div [ class "status" ]
        [ span [ class "round" ] [ text ("Manche " ++ String.fromInt game.round) ]
        , span [] [ text message ]
        ]


boardView : Model -> Game -> Maybe Int -> Int -> Html Msg
boardView model game hintSeat seat =
    let
        isHuman =
            seat == model.humanSeat

        toMove =
            not game.over && game.currentPlayer == seat

        targets =
            if isHuman then
                Selection.targets game.legalMoves model.selection

            else
                []

        hint =
            if hintSeat == Just seat then
                Maybe.map .line model.hint

            else
                Nothing
    in
    case List.drop seat game.players |> List.head of
        Just player ->
            View.Board.view
                { name = seatName model seat |> capitalize
                , toMove = toMove
                , targets = targets
                , hint = hint
                , onPlace =
                    if isHuman && humanToMove model game && not model.thinking then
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
            emptyBoard


{-| End of game banner; tiles rain over the table when the human wins.
-}
finale : Model -> Game -> Html Msg
finale model game =
    let
        scoreOf seat =
            List.drop seat game.players |> List.head |> Maybe.map .score |> Maybe.withDefault 0

        ( title, mood ) =
            case game.winner of
                Just seat ->
                    if model.watching /= Nothing then
                        ( capitalize (seatName model seat) ++ " gagne", "draw" )

                    else if seat == model.humanSeat then
                        ( "Victoire !", "won" )

                    else
                        ( "L'IA gagne", "lost" )

                Nothing ->
                    ( "Égalité", "draw" )
    in
    div [ class ("finale " ++ mood) ]
        [ if mood == "won" then
            div [ class "rain", attribute "aria-hidden" "true" ] (List.map rainTile (List.range 0 27))

          else
            text ""
        , p [ class "finale-title" ] [ text title ]
        , p [ class "finale-scores" ]
            [ text
                (shortName model model.humanSeat
                    ++ " "
                    ++ String.fromInt (scoreOf model.humanSeat)
                    ++ " – "
                    ++ String.fromInt (scoreOf (1 - model.humanSeat))
                    ++ " "
                    ++ shortName model (1 - model.humanSeat)
                )
            ]
        , button [ class "action", onClick NewGame, disabled model.thinking ] [ text "Rejouer" ]
        ]


shortName : Model -> Int -> String
shortName model seat =
    if model.watching /= Nothing then
        "IA " ++ String.fromInt (seat + 1)

    else if seat == model.humanSeat then
        "Toi"

    else
        "IA"


{-| Buttons to replay a finished game move by move.
-}
replayBar : Model -> Html Msg
replayBar model =
    let
        finished =
            Maybe.map .over model.game |> Maybe.withDefault False

        atStart =
            History.position model.history model.replay == 1

        atEnd =
            model.replay == History.end

        go navigation symbol name off =
            button [ class "secondary", onClick (ReplayTo navigation), disabled off, attribute "aria-label" name ] [ text symbol ]
    in
    if finished && History.length model.history > 0 then
        div [ class "replay" ]
            [ go First "⏮" "Début" atStart
            , go Back "◀" "Coup précédent" atStart
            , span [ class "muted" ]
                [ text
                    ("Position "
                        ++ String.fromInt (History.position model.history model.replay)
                        ++ " / "
                        ++ String.fromInt (History.length model.history + 1)
                    )
                ]
            , go Forward "▶" "Coup suivant" atEnd
            , go Last "⏭" "Fin" atEnd
            ]

    else
        text ""


{-| One falling tile, spread and timed from its index so that the rain looks
random without being so.
-}
rainTile : Int -> Html msg
rainTile index =
    let
        colors =
            [ Types.Blue, Types.Yellow, Types.Red, Types.Black, Types.White ]

        color =
            List.drop (modBy 5 index) colors |> List.head |> Maybe.withDefault Types.Blue

        percent n =
            String.fromInt n ++ "%"

        seconds n =
            String.fromFloat (toFloat n / 10) ++ "s"
    in
    Tile.tile
        [ class "rain-tile"
        , style "left" (percent (modBy 97 (index * 37 + 3)))
        , style "animation-delay" (seconds (modBy 23 (index * 7)))
        , style "animation-duration" (seconds (24 + modBy 13 (index * 5)))
        ]
        color


capitalize : String -> String
capitalize word =
    String.toUpper (String.left 1 word) ++ String.dropLeft 1 word


emptyBoard : Html msg
emptyBoard =
    text ""
