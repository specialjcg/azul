module View.Factories exposing (Config, view)

import Html exposing (Html, button, div, span, text)
import Html.Attributes exposing (class, classList, disabled, style)
import Html.Events exposing (onClick)
import Types exposing (Color, Game, Move, Selection)
import View.Tile as Tile


{-| `onPick` is `Nothing` while the human may not take tiles.
-}
type alias Config msg =
    { selection : Maybe Selection
    , hint : Maybe Move
    , onPick : Maybe (Maybe Int -> Color -> msg)
    }


view : Config msg -> Game -> Html msg
view config game =
    let
        count =
            List.length game.factories

        factories =
            List.indexedMap
                (\index tiles -> source config (Just index) (ringPosition count index) tiles [])
                game.factories

        token =
            if game.firstPlayerTokenInCenter then
                [ Tile.firstPlayerToken ]

            else
                []
    in
    div [ class "factories" ]
        (factories ++ [ source config Nothing [] game.center token ])


{-| Factory `index` of `count`, placed on an ellipse around the center,
the first one at the top.
-}
ringPosition : Int -> Int -> List (Html.Attribute msg)
ringPosition count index =
    let
        angle =
            degrees (-90 + 360 * toFloat index / toFloat (max 1 count))

        percent value =
            String.fromFloat value ++ "%"
    in
    [ style "left" (percent (50 + 40 * cos angle))
    , style "top" (percent (50 + 35 * sin angle))
    ]


source : Config msg -> Maybe Int -> List (Html.Attribute msg) -> List Color -> List (Html msg) -> Html msg
source config factory position tiles extra =
    let
        label =
            case factory of
                Just _ ->
                    Tile.sourceLabel factory

                Nothing ->
                    "Centre de table"

        content =
            extra ++ List.map (pickable config factory) tiles

        tilted =
            case factory of
                Just _ ->
                    content

                Nothing ->
                    List.indexedMap tilt content
    in
    div
        (classList
            [ ( "source", True )
            , ( "center", factory == Nothing )
            ]
            :: position
        )
        [ span [ class "source-label" ] [ text label ]
        , div [ class "source-tiles" ] tilted
        ]


{-| Tiles pushed to the center lie askew, as on a real table.
-}
tilt : Int -> Html msg -> Html msg
tilt index content =
    let
        angles =
            [ -6, 4, -2, 7, -4, 3 ]

        angle =
            List.drop (modBy (List.length angles) index) angles |> List.head |> Maybe.withDefault 0
    in
    div [ style "transform" ("rotate(" ++ String.fromInt angle ++ "deg)") ] [ content ]


pickable : Config msg -> Maybe Int -> Color -> Html msg
pickable config factory color =
    let
        isSelected =
            config.selection == Just { factory = factory, color = color }

        isHinted =
            Maybe.map (\hint -> hint.factory == factory && hint.color == color) config.hint
                |> Maybe.withDefault False

        tile =
            Tile.tile [ classList [ ( "selected", isSelected ), ( "hinted", isHinted ) ] ] color
    in
    case config.onPick of
        Just onPick ->
            button [ class "tile-button", onClick (onPick factory color) ] [ tile ]

        Nothing ->
            button [ class "tile-button", disabled True ] [ tile ]
