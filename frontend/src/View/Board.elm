module View.Board exposing (Config, view)

import Html exposing (Html, button, div, h2, span, text)
import Html.Attributes exposing (attribute, class, classList, disabled)
import Html.Events exposing (onClick)
import Types exposing (Cell, Floor, Line, Player)
import View.Tile as Tile


{-| Destinations are `Just` a line index or `Nothing` for the floor.
`targets` may receive the tiles in hand, `hint` is the analysed move's.
-}
type alias Config msg =
    { name : String
    , toMove : Bool
    , targets : List (Maybe Int)
    , hint : Maybe (Maybe Int)
    , onPlace : Maybe (Maybe Int -> msg)
    }


floorPenalties : List Int
floorPenalties =
    [ -1, -1, -2, -2, -2, -3, -3 ]


view : Config msg -> Player -> Html msg
view config player =
    div [ classList [ ( "board", True ), ( "to-move", config.toMove ) ] ]
        [ div [ class "board-header" ]
            [ h2 [] [ text config.name ]
            , if config.toMove then
                span [ class "badge" ] [ text "au trait" ]

              else
                text ""
            , span [ class "score" ] [ text (String.fromInt player.score ++ " pts") ]
            ]
        , scoreTrack player.score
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


{-| The printed 0–99 track around a real board; past 99 the marker starts
again from 0, as the 100-point tile does.
-}
scoreTrack : Int -> Html msg
scoreTrack score =
    let
        cell n =
            div [ classList [ ( "track-cell", True ), ( "marker", n == modBy 100 score ) ] ]
                [ text
                    (if modBy 5 n == 0 then
                        String.fromInt n

                     else
                        ""
                    )
                ]
    in
    div [ class "score-track", attribute "role" "img", attribute "aria-label" ("Piste de score : " ++ String.fromInt score ++ " points") ]
        (List.map cell (List.range 0 99))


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
