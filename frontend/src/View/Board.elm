module View.Board exposing (Config, view)

import Html exposing (Html, button, div, h2, span, text)
import Html.Attributes exposing (attribute, class, classList, disabled)
import Html.Events exposing (onClick)
import Types exposing (Cell, Floor, Line, Player)
import View.Tile as Tile


{-| Destinations are `Just` a line index or `Nothing` for the floor.
`targets` may receive the tiles in hand, `hint` is the analysed move's.
`finish` is `Just True` for the winner of a finished game, `Just False` for
the loser.
-}
type alias Config msg =
    { name : String
    , toMove : Bool
    , targets : List (Maybe Int)
    , hint : Maybe (Maybe Int)
    , onPlace : Maybe (Maybe Int -> msg)
    , finish : Maybe Bool
    }


floorPenalties : List Int
floorPenalties =
    [ -1, -1, -2, -2, -2, -3, -3 ]


view : Config msg -> Player -> Html msg
view config player =
    div
        [ classList
            [ ( "board", True )
            , ( "to-move", config.toMove )
            , ( "winner", config.finish == Just True )
            , ( "loser", config.finish == Just False )
            ]
        ]
        [ div [ class "board-header" ]
            [ if config.finish == Just True then
                span [ class "crown", attribute "aria-hidden" "true" ] [ text "👑" ]

              else
                text ""
            , h2 [] [ text config.name ]
            , if config.toMove then
                span [ class "badge" ] [ text "au trait" ]

              else
                text ""
            , span [ class "score" ] [ text (String.fromInt player.score ++ " pts") ]
            ]
        , div [ class "board-body" ]
            [ div [ class "pattern" ]
                [ div [ class "lines" ] (List.indexedMap (lineView config) player.lines)
                , div [ class "arrows", attribute "aria-hidden" "true" ]
                    (List.map (\_ -> span [ class "arrow" ] []) player.lines)
                ]
            , div [ class "wall", attribute "role" "img", attribute "aria-label" ("Mur de " ++ config.name) ]
                (List.map cellView player.wall)
            , floorView config player.floor
            ]
        ]


destination : Config msg -> Maybe Int -> List (Html msg) -> Html msg
destination config target content =
    let
        isTarget =
            List.member target config.targets

        classes =
            classList
                [ ( "destination", True )
                , ( "target", isTarget )
                , ( "hinted", config.hint == Just target )
                ]
    in
    case ( config.onPlace, isTarget ) of
        ( Just onPlace, True ) ->
            button [ classes, onClick (onPlace target) ] content

        _ ->
            button [ classes, disabled True ] content


lineView : Config msg -> Int -> Line -> Html msg
lineView config index line =
    let
        slot position =
            case line.color of
                Just color ->
                    if position <= line.count then
                        Tile.tile [] color

                    else
                        Tile.empty []

                Nothing ->
                    Tile.empty []
    in
    destination config (Just index) [ div [ class "line" ] (List.map slot (List.range 1 line.capacity)) ]


cellView : Cell -> Html msg
cellView cell =
    Tile.tile [ classList [ ( "ghost", not cell.filled ) ] ] cell.color


floorView : Config msg -> Floor -> Html msg
floorView config floor =
    let
        occupants =
            (if floor.firstPlayerToken then
                [ Tile.firstPlayerToken ]

             else
                []
            )
                ++ List.map (Tile.tile []) floor.tiles

        slots =
            List.indexedMap
                (\index penalty ->
                    div [ class "floor-slot" ]
                        [ List.drop index occupants |> List.head |> Maybe.withDefault (Tile.empty [])
                        , span [ class "penalty" ] [ text (String.fromInt penalty) ]
                        ]
                )
                floorPenalties
    in
    div [ class "floor" ]
        [ span [ class "floor-label" ] [ text "Plancher" ]
        , destination config Nothing [ div [ class "floor-slots" ] slots ]
        ]
