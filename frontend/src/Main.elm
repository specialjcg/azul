module Main exposing (main)

import Api
import Browser
import Html exposing (Html, button, div, h1, header, label, main_, option, p, select, span, text)
import Html.Attributes exposing (attribute, class, disabled, selected, style, value)
import Html.Events exposing (onClick, onInput)
import Http
import LocalAi
import Types exposing (AiTurn, Analysis, Color, Game, Move, Selection)
import View.Analysis
import View.Board
import View.Factories
import View.Tile as Tile


main : Program () Model Msg
main =
    Browser.element
        { init = init
        , update = update
        , view = view
        , subscriptions = always (LocalAi.replies GotLocalSearch LocalAiFailed)
        }



-- MODEL


{-| `analysis` remembers the seat its values are for.
-}
type alias Model =
    { game : Maybe Game
    , analysis : Maybe ( Int, Analysis )
    , selection : Maybe Selection
    , hint : Maybe Move
    , engine : Engine
    , simulations : Int
    , humanSeat : Int
    , thinking : Bool
    , error : Maybe String
    }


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


init : () -> ( Model, Cmd Msg )
init _ =
    ( { game = Nothing
      , analysis = Nothing
      , selection = Nothing
      , hint = Nothing
      , engine = InBrowser
      , simulations = defaultSimulations InBrowser
      , humanSeat = 0
      , thinking = True
      , error = Nothing
      }
    , Api.newGame GotGame
    )



-- UPDATE


type Msg
    = NewGame
    | SwapSeats
    | SetEngine String
    | SetSimulations String
    | GotGame (Result Http.Error Game)
    | Pick (Maybe Int) Color
    | Place (Maybe Int)
    | PlayMove Move
    | GotAiTurn (Result Http.Error AiTurn)
    | GotLocalSearch LocalAi.Reply
    | LocalAiFailed String
    | GotLocalAiGame Move Analysis (Result Http.Error Game)
    | Analyse
    | GotAnalysis Int (Result Http.Error Analysis)
    | Hint Move


update : Msg -> Model -> ( Model, Cmd Msg )
update msg model =
    case msg of
        NewGame ->
            ( { model | thinking = True, analysis = Nothing, selection = Nothing, hint = Nothing }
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
            let
                picked =
                    { factory = factory, color = color }
            in
            ( { model
                | selection =
                    if model.selection == Just picked then
                        Nothing

                    else
                        Just picked
              }
            , Cmd.none
            )

        Place line ->
            case model.selection of
                Just selection ->
                    update (PlayMove { factory = selection.factory, color = selection.color, line = line }) model

                Nothing ->
                    ( model, Cmd.none )

        PlayMove chosen ->
            case model.game of
                Just game ->
                    if humanToMove model game && List.member chosen game.legalMoves then
                        ( { model | thinking = True, selection = Nothing, hint = Nothing }
                        , Api.playMove game chosen GotGame
                        )

                    else
                        ( model, Cmd.none )

                Nothing ->
                    ( model, Cmd.none )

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


{-| Shows `game`, then lets the AI play while it is its turn.
-}
continue : Model -> Game -> ( Model, Cmd Msg )
continue model game =
    let
        next =
            { model | game = Just game }
    in
    if game.over || humanToMove model game then
        ( { next | thinking = False }, Cmd.none )

    else
        ( { next | thinking = True }
        , case model.engine of
            OnServer ->
                Api.aiMove game model.simulations GotAiTurn

            InBrowser ->
                LocalAi.search { game = game.id, simulations = model.simulations, purpose = LocalAi.Turn }
        )


{-| Shows the AI's move `played`, chosen after `analysis`.
-}
aiPlayed : Model -> Move -> Analysis -> Game -> ( Model, Cmd Msg )
aiPlayed model played analysis game =
    continue { model | analysis = Just ( 1 - model.humanSeat, analysis ), hint = Just played } game


humanToMove : Model -> Game -> Bool
humanToMove model game =
    not game.over && game.currentPlayer == model.humanSeat



-- VIEW


view : Model -> Html Msg
view model =
    div [ class "app" ]
        [ headerView model
        , case model.error of
            Just error ->
                p [ class "error" ] [ text error ]

            Nothing ->
                text ""
        , case model.game of
            Just game ->
                gameView model game

            Nothing ->
                p [ class "muted" ] [ text "Chargement…" ]
        ]


headerView : Model -> Html Msg
headerView model =
    header [ class "header" ]
        [ h1 [] [ text "Azul" ]
        , span [ class "muted" ] [ text "contre le réseau gen11 (PUCT)" ]
        , div [ class "controls" ]
            [ label []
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
            , button [ class "secondary", onClick SwapSeats, disabled model.thinking ]
                [ text
                    (if model.humanSeat == 0 then
                        "Laisser l'IA commencer"

                     else
                        "Commencer moi-même"
                    )
                ]
            , button [ class "action", onClick NewGame, disabled model.thinking ] [ text "Nouvelle partie" ]
            ]
        ]


simulationOption : Int -> Int -> Html Msg
simulationOption current count =
    option [ value (String.fromInt count), selected (count == current) ] [ text (String.fromInt count) ]


gameView : Model -> Game -> Html Msg
gameView model game =
    let
        humanTurn =
            humanToMove model game && not model.thinking

        aiSeat =
            1 - model.humanSeat
    in
    main_ [ class "layout" ]
        [ div [ class "table" ]
            [ statusLine model game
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
                [ boardView model game model.humanSeat
                , boardView model game aiSeat
                ]
            ]
        , View.Analysis.view
            { perspective =
                case model.analysis of
                    Just ( seat, _ ) ->
                        if seat == model.humanSeat then
                            "Tes chances"

                        else
                            "Chances de l'IA"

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
    if seat == model.humanSeat then
        "toi"

    else
        "l'IA"


statusLine : Model -> Game -> Html Msg
statusLine model game =
    let
        message =
            if game.over then
                case game.winner of
                    Just seat ->
                        if seat == model.humanSeat then
                            "Partie finie : tu gagnes !"

                        else
                            "Partie finie : l'IA gagne."

                    Nothing ->
                        "Partie finie : égalité."

            else if model.thinking then
                "L'IA réfléchit…"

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


boardView : Model -> Game -> Int -> Html Msg
boardView model game seat =
    let
        isHuman =
            seat == model.humanSeat

        toMove =
            not game.over && game.currentPlayer == seat

        targets =
            case ( isHuman, model.selection ) of
                ( True, Just selection ) ->
                    game.legalMoves
                        |> List.filter (\candidate -> candidate.factory == selection.factory && candidate.color == selection.color)
                        |> List.map .line

                _ ->
                    []

        hint =
            if Maybe.map Tuple.first model.analysis == Just seat then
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
                    if seat == model.humanSeat then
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
                ("Toi "
                    ++ String.fromInt (scoreOf model.humanSeat)
                    ++ " – "
                    ++ String.fromInt (scoreOf (1 - model.humanSeat))
                    ++ " IA"
                )
            ]
        , button [ class "action", onClick NewGame, disabled model.thinking ] [ text "Rejouer" ]
        ]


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
